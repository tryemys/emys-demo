package client

import (
	"fmt"
	"log/slog"
	"maps"
	"time"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys/v2/pkg/fts"
	"github.com/tryemys/emys/v2/pkg/ftsbuiltin"
	"github.com/tryemys/emys/v2/pkg/textproc"
)

func selectScorer(kind string) (fts.Scorer, error) {
	switch kind {
	case "", "none":
		return nil, nil
	case "bm25":
		return fts.BM25(), nil
	case "tfidf":
		return fts.TFIDF(), nil
	default:
		return nil, fmt.Errorf("unknown scorer %q", kind)
	}
}

func selectScoringOption(cfg config.FTSConfig) (*fts.Option, error) {
	scorer, err := selectScorer(cfg.Scorer)
	if err != nil {
		return nil, err
	}
	if rankProfileConfigured(cfg.RankProfile) {
		if scorer == nil {
			return nil, fmt.Errorf("rank profile requires scorer")
		}
		return fts.WithRankProfile(fts.RankProfile{
			Name:         cfg.RankProfile.Name,
			Base:         scorer,
			FieldWeights: fts.FieldWeights(maps.Clone(cfg.RankProfile.FieldWeights)),
			QueryTypeWeights: fts.QueryTypeWeights{
				Term:       cfg.RankProfile.QueryTypeWeights.Term,
				Prefix:     cfg.RankProfile.QueryTypeWeights.Prefix,
				Phrase:     cfg.RankProfile.QueryTypeWeights.Phrase,
				NearPhrase: cfg.RankProfile.QueryTypeWeights.NearPhrase,
			},
		}), nil
	}
	if scorer == nil {
		return nil, nil
	}
	return fts.WithScorer(scorer), nil
}

func rankProfileLabel(profile config.RankProfileConfig) string {
	if !rankProfileConfigured(profile) {
		return ""
	}
	if profile.Name != "" {
		return profile.Name
	}
	return "custom"
}

func rankProfileConfigured(profile config.RankProfileConfig) bool {
	return len(profile.FieldWeights) > 0 || profile.QueryTypeWeights != (config.QueryTypeWeightsConfig{})
}

func buildService(log *slog.Logger, cfg *config.Config, keyGen fts.KeyGenerator, registry *fts.SnapshotRegistry, pipeline textproc.Pipeline) (*fts.Service, bool, error) {
	if cfg == nil {
		return nil, false, fmt.Errorf("nil config")
	}

	scorerOpt, err := selectScoringOption(cfg.FTS)
	if err != nil {
		return nil, false, err
	}

	serviceOpts := []*fts.Option{fts.WithPipeline(pipeline)}
	if scorerOpt != nil {
		serviceOpts = append(serviceOpts, scorerOpt)
	}
	serviceOpts = append(serviceOpts,
		fts.WithCompactionLoadFactor(cfg.FTS.Compaction.LoadFactor),
		fts.WithAutoCompactionCheck(cfg.FTS.Compaction.AutoCheck),
		fts.WithCompactionCallback(func(stats fts.CompactionStats) {
			log.Warn("FTS compaction threshold reached",
				"load_factor", stats.TombstoneLoadFactor,
				"threshold", cfg.FTS.Compaction.LoadFactor,
				"tombstoned_docs", stats.TombstonedDocs,
				"live_docs", stats.LiveDocs,
				"total_assigned_docs", stats.TotalAssignedDocs,
			)
		}),
	)

	if cfg.FTS.Persistence.LoadOnStart {
		svc, ok, err := tryLoadPersistence(log, cfg, keyGen, registry, serviceOpts)
		if err != nil {
			return nil, false, err
		}
		if !ok {
			return nil, false, fmt.Errorf("missing lexical index at %s; run build", cfg.FTS.Persistence.Path)
		}
		return svc, true, nil
	}

	searchFilter, err := selectFilter(cfg)
	if err != nil {
		return nil, false, err
	}

	if searchFilter != nil {
		serviceOpts = append(serviceOpts, fts.WithFilter(searchFilter))
	}

	svc := fts.NewMultiField(func(string) (fts.MutableIndex, error) {
		return selectIndex(cfg.FTS.Index)
	}, keyGen, serviceOpts...)
	return svc, false, nil
}

func selectKeyGenerator(kind string) (fts.KeyGenerator, error) {
	switch kind {
	case "word":
		return fts.WordKeys, nil
	default:
		return nil, fmt.Errorf("unknown keygen %q", kind)
	}
}

func selectIndex(name string) (fts.MutableIndex, error) {
	return ftsbuiltin.BuildIndex(name)
}

func selectFilter(cfg *config.Config) (fts.Filter, error) {
	return ftsbuiltin.BuildFilter(cfg.FTS.Filter, buildFilterOptions(cfg))
}

func buildFilterOptions(cfg *config.Config) ftsbuiltin.FilterOptions {
	if cfg == nil {
		return ftsbuiltin.FilterOptions{}
	}

	return ftsbuiltin.FilterOptions{
		BloomExpectedItems:  cfg.FTS.Bloom.ExpectedItems,
		BloomBitsPerItem:    cfg.FTS.Bloom.BitsPerItem,
		BloomK:              cfg.FTS.Bloom.K,
		CuckooBucketCount:   cfg.FTS.Cuckoo.BucketCount,
		CuckooBucketSize:    cfg.FTS.Cuckoo.BucketSize,
		CuckooMaxKicks:      cfg.FTS.Cuckoo.MaxKicks,
		RibbonExpectedItems: cfg.FTS.Ribbon.ExpectedItems,
		RibbonExtraCells:    cfg.FTS.Ribbon.ExtraCells,
		RibbonWindowSize:    cfg.FTS.Ribbon.WindowSize,
		RibbonSeed:          cfg.FTS.Ribbon.Seed,
		RibbonMaxAttempts:   cfg.FTS.Ribbon.MaxAttempts,
	}
}

func buildFilterIfNeeded(log *slog.Logger, svc *fts.Service) error {
	if svc == nil {
		return nil
	}

	startedAt := time.Now()
	if err := svc.BuildFilter(); err != nil {
		return fmt.Errorf("build search filter: %w", err)
	}

	log.Info("Search filter finalized", "duration", time.Since(startedAt))
	return nil
}

func buildPipeline(cfg *config.Config) (textproc.Pipeline, error) {
	if cfg.FTS.Pipeline.Preset == "observability" {
		return textproc.ObservabilityPipeline(), nil
	}

	filters := make([]textproc.Filter, 0, 4)

	if cfg.FTS.Pipeline.Lowercase {
		filters = append(filters, textproc.LowercaseFilter{})
	}

	if cfg.FTS.Pipeline.MinLength > 0 {
		filters = append(filters, textproc.MinLengthOrNumericFilter{MinLength: cfg.FTS.Pipeline.MinLength})
	}

	if cfg.FTS.Pipeline.StopwordsEN {
		filters = append(filters, textproc.EnglishStopwordFilter{})
	}

	if cfg.FTS.Pipeline.StopwordsRU {
		filters = append(filters, textproc.RussianStopwordFilter{})
	}

	if cfg.FTS.Pipeline.StemEN {
		filters = append(filters, textproc.EnglishStemFilter{})
	}

	if cfg.FTS.Pipeline.StemRU {
		filters = append(filters, textproc.RussianStemFilter{})
	}

	return textproc.NewNamedPipeline("demo-custom", textproc.AlnumTokenizer{}, filters...)
}
