package client

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys/v2/pkg/fts"
	"github.com/tryemys/emys/v2/pkg/fts/persistence"
)

func tryLoadPersistence(log *slog.Logger, cfg *config.Config, keyGen fts.KeyGenerator, registry *fts.SnapshotRegistry, serviceOpts []*fts.Option) (*fts.Service, bool, error) {
	if cfg == nil || cfg.FTS.Persistence.Path == "" {
		return nil, false, nil
	}

	expectedFilter := cfg.FTS.Filter
	if expectedFilter == "none" {
		expectedFilter = ""
	}

	switch cfg.FTS.Persistence.Format {
	case "snapshot":
		indexPath := persistenceSnapshotIndexPath(cfg)
		filterPath := persistenceSnapshotFilterPath(cfg)
		if expectedFilter == "" {
			if _, err := os.Stat(filterPath); errors.Is(err, os.ErrNotExist) {
				filterPath = ""
			} else if err != nil && filterPath != "" {
				return nil, false, fmt.Errorf("check persistence filter path: %w", err)
			}
		}
		loaded, err := persistence.LoadSnapshot(persistence.SnapshotPaths{IndexPath: indexPath, FilterPath: filterPath}, keyGen, persistence.SnapshotLoadOptions{
			Registry: registry,
			IndexFactory: func(string) (fts.MutableIndex, error) {
				return selectIndex(cfg.FTS.Index)
			},
		}, serviceOpts...)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil, false, nil
			}
			return nil, false, err
		}
		if loaded.IndexName != "" && loaded.IndexName != cfg.FTS.Index {
			log.Warn("Snapshot index type differs from config",
				"snapshot_index", loaded.IndexName,
				"config_index", cfg.FTS.Index,
				"path", indexPath,
			)
		}
		if loaded.FilterName != expectedFilter {
			log.Warn("Snapshot filter type differs from config",
				"snapshot_filter", loaded.FilterName,
				"config_filter", cfg.FTS.Filter,
				"path", filterPath,
			)
		}
		log.Info("Loaded snapshot persistence", "index_path", indexPath, "filter_path", filterPath)
		return loaded.Service, true, nil
	case "segment":
		loaded, err := persistence.LoadSegment(
			persistence.SegmentPaths{Dir: cfg.FTS.Persistence.Path},
			keyGen,
			persistence.SegmentLoadOptions{Access: persistenceAccessMode(cfg), Registry: registry},
			serviceOpts...,
		)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil, false, nil
			}
			return nil, false, err
		}
		if loaded.FilterName != expectedFilter {
			log.Warn("Segment filter type differs from config",
				"segment_filter", loaded.FilterName,
				"config_filter", cfg.FTS.Filter,
				"path", cfg.FTS.Persistence.Path,
			)
		}
		log.Info("Loaded segment persistence", "dir_path", cfg.FTS.Persistence.Path, "access", cfg.FTS.Persistence.Access)
		return loaded.Service, true, nil
	default:
		return nil, false, fmt.Errorf("unsupported persistence format %q", cfg.FTS.Persistence.Format)
	}
}

func savePersistenceIfEnabled(ctx context.Context, log *slog.Logger, cfg *config.Config, svc *fts.Service, registry *fts.SnapshotRegistry) error {
	if cfg == nil || svc == nil {
		return nil
	}

	if !cfg.FTS.Persistence.Enabled || !cfg.FTS.Persistence.SaveOnBuild {
		return nil
	}

	filterName := cfg.FTS.Filter
	if filterName == "none" {
		filterName = ""
	}
	opts := persistence.SaveOptions{
		BufferSize:     cfg.FTS.Persistence.BufferSize,
		FlushThreshold: cfg.FTS.Persistence.FlushThreshold,
		SyncFile:       cfg.FTS.Persistence.SyncFile,
		Registry:       registry,
	}

	switch cfg.FTS.Persistence.Format {
	case "snapshot":
		indexPath := persistenceSnapshotIndexPath(cfg)
		filterPath := persistenceSnapshotFilterPath(cfg)
		if err := persistence.SaveSnapshot(persistence.SnapshotPaths{IndexPath: indexPath, FilterPath: filterPath}, svc, cfg.FTS.Index, filterName, opts); err != nil {
			return err
		}
		log.Info("FTS snapshot persisted", "index_path", indexPath, "filter_path", filterPath)
		return nil
	case "segment":
		if err := persistence.SaveSegment(ctx, persistence.SegmentPaths{Dir: cfg.FTS.Persistence.Path}, svc, filterName, opts); err != nil {
			return err
		}
		log.Info("FTS segment persisted", "dir_path", cfg.FTS.Persistence.Path)
		return nil
	default:
		return fmt.Errorf("unsupported persistence format %q", cfg.FTS.Persistence.Format)
	}
}

func persistenceSnapshotIndexPath(cfg *config.Config) string {
	if cfg == nil {
		return ""
	}
	return filepath.Join(cfg.FTS.Persistence.Path, "index.fidx")
}

func persistenceSnapshotFilterPath(cfg *config.Config) string {
	if cfg == nil {
		return ""
	}
	return filepath.Join(cfg.FTS.Persistence.Path, "filter.fidx")
}

func persistenceAccessMode(cfg *config.Config) persistence.AccessMode {
	if cfg == nil {
		return persistence.AccessFile
	}
	switch cfg.FTS.Persistence.Access {
	case "mmap":
		return persistence.AccessMmap
	default:
		return persistence.AccessFile
	}
}
