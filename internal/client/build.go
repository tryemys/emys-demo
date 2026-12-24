package client

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"github.com/tryemys/emys-demo/internal/adapters/loader/wiki"
	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys-demo/internal/corpus"
	"github.com/tryemys/emys-demo/internal/domain/models"
	"github.com/tryemys/emys/v2/pkg/embedding"
	"github.com/tryemys/emys/v2/pkg/semantic/index"
)

func loadSource(ctx context.Context, log *slog.Logger, cfg *config.Config) ([]models.Document, error) {
	docs, err := wiki.New(log, cfg.DumpPath, cfg.MaxDocuments).LoadDocuments(ctx)
	if err != nil {
		return nil, fmt.Errorf("load Wikipedia dump: %w", err)
	}
	seen := make(map[string]int, len(docs))
	out := docs[:0]
	for _, doc := range docs {
		if strings.TrimSpace(doc.Title) == "" && strings.TrimSpace(doc.Abstract) == "" {
			continue
		}
		if pos, ok := seen[doc.ID]; ok {
			if out[pos] != doc {
				return nil, fmt.Errorf("conflicting source document ID %s", doc.ID)
			}
			continue
		}
		seen[doc.ID] = len(out)
		out = append(out, doc)
	}
	if len(out) == 0 {
		return nil, errors.New("empty corpus: no documents with a title or abstract")
	}
	return out, nil
}

func Build(ctx context.Context, log *slog.Logger, cfg *config.Config) error {
	cfg, provider, err := resolveCorpus(ctx, log, *cfg)
	if err != nil {
		return err
	}
	docs, err := loadSource(ctx, log, cfg)
	if err != nil {
		return err
	}
	path := cfg.DocumentsPath
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	unlock, err := lockPreparation(dir)
	if err != nil {
		return err
	}
	defer unlock()
	digest, err := corpus.Digest(ctx, docs)
	if err != nil {
		return err
	}
	state, err := corpus.ReadState(path)
	fresh := errors.Is(err, os.ErrNotExist)
	if err != nil && !fresh {
		return err
	}
	buildLexical := fresh
	if fresh {
		if _, err := os.Lstat(path); !os.IsNotExist(err) {
			return fmt.Errorf("unmanaged display file %s; choose a fresh documents_path", path)
		}
		_, err := os.Lstat(cfg.FTS.Persistence.Path)
		if err != nil && !os.IsNotExist(err) {
			return err
		}
		if err == nil {
			return errors.New("existing lexical files without preparation metadata; choose a fresh data_dir and rebuild (see README.md)")
		}
		state = corpus.State{Version: 1, Documents: digest}
		state.Settings, err = lexicalSettings(cfg.FTS)
		if err != nil {
			return err
		}
	} else {
		if state.Documents != digest || (state.SemanticSettings != "") != cfg.Semantic.Enabled {
			return errors.New("corpus or enabled indexes changed; run build with a fresh data_dir")
		}
		_, statErr := os.Lstat(cfg.FTS.Persistence.Path)
		buildLexical = !state.Ready && os.IsNotExist(statErr)
		if buildLexical {
			settings, err := lexicalSettings(cfg.FTS)
			if err != nil || settings != state.Settings {
				return errors.New("cannot resume with different lexical settings")
			}
		} else if err := checkLexical(ctx, cfg, state); err != nil {
			return err
		}
	}
	if buildLexical && !cfg.FTS.Persistence.SaveOnBuild {
		return errors.New("set fts.persistence.save_on_build=true for a new index")
	}
	var runtime *semanticRuntime
	if cfg.Semantic.Enabled {
		runtime, err = prepareSemantic(ctx, log, cfg.Semantic, provider, &state, fresh)
		if err != nil {
			return err
		}
	}
	if buildLexical {
		if err := prepareLexical(ctx, log, *cfg, docs, &state); err != nil {
			return fmt.Errorf("build lexical index: %w", err)
		}
	} else if state.Ready {
		state.Ready = false
		if err := state.Save(path); err != nil {
			return err
		}
	}
	if runtime != nil {
		if err := populateSemanticDocuments(ctx, log, runtime, docs); err != nil {
			return err
		}
		if _, err := runSemanticCompaction(ctx, log, runtime); err != nil {
			return err
		}
		stats := runtime.service.Statistics()
		if stats.Documents != len(docs) || stats.Pending {
			return errors.New("semantic checkpoint does not cover the corpus")
		}
		state.Generation = stats.Storage.Generation
	}
	if err := corpus.Save(ctx, path, docs); err != nil {
		return fmt.Errorf("publish display documents: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	state.Ready = true
	if err := state.Save(path); err != nil {
		return fmt.Errorf("publish ready state: %w", err)
	}
	log.Info("Corpus ready", "documents", len(docs), "generation", state.Generation.ID, "display", path)
	return nil
}

func prepareLexical(ctx context.Context, log *slog.Logger, cfg config.Config, docs []models.Document, state *corpus.State) error {
	target := filepath.Clean(cfg.FTS.Persistence.Path)
	parent := filepath.Dir(target)
	if err := os.MkdirAll(parent, 0755); err != nil {
		return err
	}
	stage, err := os.MkdirTemp(parent, ".lexical-*")
	if err != nil {
		return err
	}
	defer func() {
		if err := os.RemoveAll(stage); err != nil {
			log.Warn("Could not remove temporary index", "path", stage, "error", err)
		}
	}()
	cfg.FTS.Persistence.Path = stage
	svc, registry, err := lexical(log, cfg, false)
	if err != nil {
		return err
	}
	for _, doc := range docs {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := indexDocument(ctx, svc, doc); err != nil {
			return fmt.Errorf("index %s: %w", doc.ID, err)
		}
	}
	if err := buildFilterIfNeeded(log, svc); err != nil {
		return err
	}
	if err := savePersistenceIfEnabled(ctx, log, &cfg, svc, registry); err != nil {
		return err
	}
	state.Lexical, err = corpus.LexicalStamp(ctx, stage)
	if err != nil {
		return err
	}
	// If interrupted before rename, the next build can rebuild the missing
	// lexical directory. No semantic documents have been added at this point.
	if err := state.Save(cfg.DocumentsPath); err != nil {
		return err
	}
	return os.Rename(stage, target)
}

func prepareSemantic(
	ctx context.Context,
	log *slog.Logger,
	cfg config.SemanticConfig,
	provider embedding.Client,
	state *corpus.State,
	fresh bool,
) (*semanticRuntime, error) {
	settings, err := semanticSettings(cfg)
	if err != nil {
		return nil, err
	}
	if !fresh && settings != state.SemanticSettings {
		return nil, errors.New("semantic build settings changed; run build with a new data_dir")
	}
	state.SemanticSettings = settings
	p := cfg.Persistence
	_, err = os.Stat(filepath.Join(p.Path, "CURRENT"))
	if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	if err != nil && (!fresh || !p.SaveOnBuild) {
		return nil, fmt.Errorf("missing semantic CURRENT; use a fresh set with save_on_build=true: %w", err)
	}
	if os.IsNotExist(err) {
		entries, err := os.ReadDir(p.Path)
		if err != nil && !os.IsNotExist(err) {
			return nil, err
		}
		if len(entries) != 0 {
			return nil, errors.New("nonempty semantic directory without CURRENT; choose a fresh data_dir")
		}
	}
	r, err := newSemanticRuntime(ctx, log, cfg, provider)
	if err != nil {
		return nil, err
	}
	stats := r.service.Statistics()
	if fresh && stats.Documents != 0 {
		return nil, errors.New("existing semantic documents without preparation metadata; choose a fresh data_dir")
	}
	info, err := index.Inspect(ctx, p.Path, r.openOptions.Limits)
	if err != nil {
		return nil, err
	}
	if info.Generation != stats.Storage.Generation ||
		(!fresh && info.IndexID != state.IndexID) || (state.Ready && info.Generation != state.Generation) {
		return nil, errors.New("unexpected semantic index or generation; verify paths before preparing")
	}
	build := info.IndexConfig.Build
	if cfg.Chunking != nil && info.Pipeline.Chunking != cfg.Chunking.Config() {
		return nil, errors.New("semantic.chunking differs from the stored pipeline; run build with a new data_dir")
	}
	if build.MaxNeighbors != cfg.Build.MaxNeighbors || build.EfConstruction != cfg.Build.EfConstruction ||
		info.IndexConfig.Operational.Capacity.MaxLiveVectors != cfg.MaxLiveVectors {
		return nil, errors.New("incompatible semantic build parameters; use original settings or a new store")
	}
	state.IndexID = info.IndexID
	return r, nil
}
