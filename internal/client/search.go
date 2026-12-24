package client

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys-demo/internal/corpus"
	"github.com/tryemys/emys-demo/internal/domain/models"
	"github.com/tryemys/emys/v2/pkg/fts"
	"github.com/tryemys/emys/v2/pkg/ftsbuiltin"
	"github.com/tryemys/emys/v2/pkg/ftsstats"
	"github.com/tryemys/emys/v2/pkg/semantic/service"
)

func fingerprint(v any) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(b)), nil
}

func lexicalSettings(cfg config.FTSConfig) (string, error) {
	cfg.Persistence = config.PersistenceConfig{Format: cfg.Persistence.Format}
	return fingerprint(cfg)
}

func semanticSettings(cfg config.SemanticConfig) (string, error) {
	return fingerprint(struct {
		Build    config.SemanticBuildConfig
		Capacity int
	}{cfg.Build, cfg.MaxLiveVectors})
}

func lexical(log *slog.Logger, cfg config.Config, load bool) (*fts.Service, *fts.SnapshotRegistry, error) {
	registry, err := ftsbuiltin.NewSnapshotRegistry()
	if err != nil {
		return nil, nil, err
	}
	keyGen, err := selectKeyGenerator(cfg.FTS.KeyGen)
	if err != nil {
		return nil, nil, err
	}
	pipeline, err := buildPipeline(&cfg)
	if err != nil {
		return nil, nil, err
	}
	svc, err := buildService(log, &cfg, keyGen, registry, pipeline, load)
	return svc, registry, err
}

func checkLexical(ctx context.Context, cfg *config.Config, state corpus.State) error {
	settings, err := lexicalSettings(cfg.FTS)
	if err != nil {
		return err
	}
	if settings != state.Settings {
		return errors.New("incompatible lexical settings; run build with fresh paths")
	}
	actual, err := corpus.LexicalStamp(ctx, cfg.FTS.Persistence.Path)
	if err != nil {
		return fmt.Errorf("check lexical files (run build): %w", err)
	}
	if actual != state.Lexical {
		return errors.New("lexical files changed; check data_dir or build a fresh corpus")
	}
	return nil
}

func openSearch(ctx context.Context, log *slog.Logger, cfg *config.Config) (*serviceAdapter, map[string]models.Document, error) {
	cfg, provider, err := resolveCorpus(ctx, log, *cfg)
	if err != nil {
		return nil, nil, err
	}
	state, err := corpus.ReadState(cfg.DocumentsPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, fmt.Errorf("no prepared corpus; %s: %w", buildHint(cfg), err)
	}
	if err != nil {
		return nil, nil, err
	}
	if !state.Ready {
		return nil, nil, errors.New("incomplete corpus; rerun build with the original dump")
	}
	docs, err := corpus.Load(ctx, cfg.DocumentsPath, state.Documents)
	if err != nil {
		return nil, nil, err
	}
	if err := checkLexical(ctx, cfg, state); err != nil {
		return nil, nil, err
	}
	svc, _, err := lexical(log, *cfg, true)
	if err != nil {
		return nil, nil, fmt.Errorf("open lexical index: %w", err)
	}
	engine := &serviceAdapter{service: svc, searchStats: ftsstats.NewSearchStats(64)}
	if cfg.Semantic.Enabled {
		if state.Generation.ID == 0 {
			return nil, nil, errors.New("lexical-only corpus; disable semantic or build both indexes in a new data_dir")
		}
		settings, err := semanticSettings(cfg.Semantic)
		if err != nil || settings != state.SemanticSettings {
			return nil, nil, errors.New("semantic build settings changed; use the original settings or run build with a new data_dir")
		}
		if _, err := os.Stat(filepath.Join(cfg.Semantic.Persistence.Path, "CURRENT")); err != nil {
			return nil, nil, fmt.Errorf("check semantic store (%s): %w", buildHint(cfg), err)
		}
		engine.semanticService, err = service.Open(ctx, provider, semanticOpenOptions(cfg.Semantic.Persistence))
		if err != nil {
			return nil, nil, fmt.Errorf("open semantic index (check CURRENT and prepared model): %w", err)
		}
		if engine.semanticService.Statistics().Storage.Generation != state.Generation {
			return nil, nil, errors.New("semantic generation differs from prepared corpus; check paths and run build")
		}
		engine.semanticSearch.EfSearch = cfg.Semantic.Search.EfSearch
	}
	return engine, docs, nil
}

func buildHint(cfg *config.Config) string {
	command := "go run ./cmd/build"
	if cfg.ModelScoped {
		command += " -model " + cfg.Semantic.Model
	}
	return "use '" + command + "' with the same -config"
}

func Search(ctx context.Context, log *slog.Logger, cfg *config.Config) error {
	engine, docs, err := openSearch(ctx, log, cfg)
	if err != nil {
		return err
	}
	f := cfg.FTS
	return runCUI(ctx, log, f.Index, f.Scorer, rankProfileLabel(f.RankProfile), f.Filter, engine, docs)
}
