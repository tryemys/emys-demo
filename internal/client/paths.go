package client

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys/v2/pkg/embedding"
)

// Resolve on a copy: the caller may reuse the same base config for another model.
func resolveCorpus(ctx context.Context, log *slog.Logger, cfg config.Config) (*config.Config, embedding.Client, error) {
	if !cfg.FTS.Persistence.Enabled || (cfg.Semantic.Enabled && !cfg.Semantic.Persistence.Enabled) {
		return nil, nil, errors.New("corpus requires persistence.enabled for every enabled index")
	}
	if cfg.ModelScoped && cfg.DataDir == "" {
		return nil, nil, errors.New("-model requires data_dir in the corpus YAML")
	}
	if !cfg.Semantic.Enabled {
		return &cfg, nil, validatePaths(&cfg)
	}
	log.Info("Connecting to llama-server; first use may download model weights", "model", cfg.Semantic.Model)
	provider, err := connect(ctx, cfg.Semantic)
	if err != nil {
		if cfg.ModelScoped {
			return nil, nil, fmt.Errorf("resolve model %q: %w", cfg.Semantic.Model, err)
		}
		return nil, nil, err
	}
	m := provider.Model()
	if cfg.ModelScoped {
		name, err := modelDirName(m)
		if err != nil {
			return nil, nil, err
		}
		cfg.SetCorpusPaths(filepath.Join(cfg.DataDir, "models", name))
	}
	if err := validatePaths(&cfg); err != nil {
		return nil, nil, err
	}
	log.Info("Embedding model ready", "model", cfg.Semantic.Model, "id", m.ID, "revision", m.Revision,
		"dimensions", m.Dimensions, "context_tokens", m.ContextTokens, "path", cfg.Semantic.Persistence.Path)
	return &cfg, provider, nil
}

func validatePaths(cfg *config.Config) error {
	paths := []string{cfg.DocumentsPath, cfg.DocumentsPath + ".state.json", cfg.DumpPath, cfg.FTS.Persistence.Path}
	if cfg.Semantic.Enabled {
		paths = append(paths, cfg.Semantic.Persistence.Path)
	}
	for i, path := range paths {
		if path == "" {
			return errors.New("empty corpus or index path")
		}
		abs, err := filepath.Abs(path)
		if err != nil {
			return err
		}
		for _, other := range paths[:i] {
			sep := string(filepath.Separator)
			if strings.HasPrefix(abs+sep, other+sep) || strings.HasPrefix(other+sep, abs+sep) {
				return fmt.Errorf("use disjoint paths for dump, documents and indexes: %s overlaps %s", abs, other)
			}
		}
		paths[i] = abs
	}
	return nil
}

var unsafeModelChars = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func modelDirName(m embedding.Model) (string, error) {
	// This JSON layout is part of the on-disk format. Keep it independent of
	// field order and future additions to embedding.Model.
	digest, err := fingerprint(struct {
		Version        int
		ID             string
		Revision       string
		Dimensions     int
		ContextTokens  int
		DocumentPrefix string
		QueryPrefix    string
	}{1, m.ID, m.Revision, m.Dimensions, m.ContextTokens, m.DocumentPrefix, m.QueryPrefix})
	if err != nil {
		return "", err
	}
	label := unsafeModelChars.ReplaceAllString(strings.TrimPrefix(m.ID, "llama.cpp/"), "-")
	label = strings.Trim(label, "-_")
	if label == "" {
		label = "model"
	}
	return label[:min(len(label), 32)] + "-" + digest, nil
}
