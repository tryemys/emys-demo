package config

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/tryemys/emys/v2/pkg/chunk"
	"github.com/tryemys/emys/v2/pkg/vector/hnsw"
	"gopkg.in/yaml.v3"
)

type Config struct {
	ModelScoped   bool           `yaml:"-"`
	DumpPath      string         `yaml:"dump_path"`
	DataDir       string         `yaml:"data_dir"`
	DocumentsPath string         `yaml:"documents_path"`
	MaxDocuments  int            `yaml:"max_documents"`
	FTS           FTSConfig      `yaml:"fts"`
	Semantic      SemanticConfig `yaml:"semantic"`
}

type SemanticConfig struct {
	ModelProfile        `yaml:",inline"`
	Model               string                    `yaml:"model"`
	Enabled             bool                      `yaml:"enabled"`
	Workers             int                       `yaml:"workers"`
	DocumentBatch       int                       `yaml:"document_batch"`
	EmbedBatch          int                       `yaml:"embed_batch"`
	LlamaURL            string                    `yaml:"llama_url"`
	CheckpointDocuments int                       `yaml:"checkpoint_documents"`
	MaxLiveVectors      int                       `yaml:"max_live_vectors"`
	Build               SemanticBuildConfig       `yaml:"build"`
	Chunking            *ChunkingConfig           `yaml:"chunking"`
	Search              SemanticSearchConfig      `yaml:"search"`
	Persistence         SemanticPersistenceConfig `yaml:"persistence"`
	Compaction          SemanticCompactionConfig  `yaml:"compaction"`
}

type ChunkingConfig struct {
	TargetBytes  int `yaml:"target_bytes"`
	MaxBytes     int `yaml:"max_bytes"`
	OverlapBytes int `yaml:"overlap_bytes"`
}

func (c ChunkingConfig) Config() chunk.Config {
	return chunk.Config(c)
}

type SemanticBuildConfig struct {
	MaxNeighbors   int `yaml:"max_neighbors"`
	EfConstruction int `yaml:"ef_construction"`
}

type SemanticSearchConfig struct {
	EfSearch int `yaml:"ef_search"`
}

type SemanticPersistenceConfig struct {
	Quantize     bool   `yaml:"quantize"`
	Enabled      bool   `yaml:"enabled"`
	Path         string `yaml:"path"`
	SaveOnBuild  bool   `yaml:"save_on_build"`
	MaxFileBytes uint64 `yaml:"max_file_bytes"`
	MaxLoadBytes uint64 `yaml:"max_load_bytes"`
}

type SemanticCompactionConfig struct {
	Mode                  string `yaml:"mode"`
	MergeSegmentThreshold int    `yaml:"merge_segment_threshold"`
	StaleRowThreshold     int    `yaml:"stale_row_threshold"`
	MaxRebuildRows        int    `yaml:"max_rebuild_rows"`
	RetainGenerations     int    `yaml:"retain_generations"`
	Enabled               bool   `yaml:"enabled"`
	Prune                 bool   `yaml:"prune"`
}

type FTSConfig struct {
	Index       string            `yaml:"index"`
	KeyGen      string            `yaml:"keygen"`
	Scorer      string            `yaml:"scorer"`
	RankProfile RankProfileConfig `yaml:"rank_profile"`
	Filter      string            `yaml:"filter"`
	Persistence PersistenceConfig `yaml:"persistence"`
	Compaction  CompactionConfig  `yaml:"compaction"`
	Bloom       BloomConfig       `yaml:"bloom"`
	Cuckoo      CuckooConfig      `yaml:"cuckoo"`
	Ribbon      RibbonConfig      `yaml:"ribbon"`
	Pipeline    PipelineConfig    `yaml:"pipeline"`
}

type RankProfileConfig struct {
	Name             string                 `yaml:"name"`
	FieldWeights     map[string]float64     `yaml:"field_weights"`
	QueryTypeWeights QueryTypeWeightsConfig `yaml:"query_type_weights"`
}

type QueryTypeWeightsConfig struct {
	Term       float64 `yaml:"term"`
	Prefix     float64 `yaml:"prefix"`
	Phrase     float64 `yaml:"phrase"`
	NearPhrase float64 `yaml:"near_phrase"`
}

type CompactionConfig struct {
	LoadFactor float64 `yaml:"load_factor"`
	AutoCheck  bool    `yaml:"auto_check"`
}

type PersistenceConfig struct {
	Enabled        bool   `yaml:"enabled"`
	Format         string `yaml:"format"`
	Access         string `yaml:"access"`
	Path           string `yaml:"path"`
	SaveOnBuild    bool   `yaml:"save_on_build"`
	BufferSize     int    `yaml:"buffer_size"`
	FlushThreshold int    `yaml:"flush_threshold"`
	SyncFile       bool   `yaml:"sync_file"`
}

type BloomConfig struct {
	ExpectedItems uint64 `yaml:"expected_items"`
	BitsPerItem   uint64 `yaml:"bits_per_item"`
	K             uint64 `yaml:"k"`
}

type CuckooConfig struct {
	BucketCount int `yaml:"bucket_count"`
	BucketSize  int `yaml:"bucket_size"`
	MaxKicks    int `yaml:"max_kicks"`
}

type RibbonConfig struct {
	ExpectedItems uint32 `yaml:"expected_items"`
	ExtraCells    uint32 `yaml:"extra_cells"`
	WindowSize    uint32 `yaml:"window_size"`
	Seed          uint64 `yaml:"seed"`
	MaxAttempts   uint32 `yaml:"max_attempts"`
}

type PipelineConfig struct {
	Preset      string `yaml:"preset"`
	Lowercase   bool   `yaml:"lowercase"`
	StopwordsEN bool   `yaml:"stopwords_en"`
	StopwordsRU bool   `yaml:"stopwords_ru"`
	StemEN      bool   `yaml:"stem_en"`
	StemRU      bool   `yaml:"stem_ru"`
	MinLength   int    `yaml:"min_length"`
}

func decodeYAML(data []byte, path string, dst any) error {
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	decoder.KnownFields(true)
	if err := decoder.Decode(dst); err != nil {
		return fmt.Errorf("read config %q: %w", path, err)
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("expected a single YAML document in %q", path)
	}
	return nil
}

func Load(configPath string) (*Config, string, error) {
	return LoadWithModel(configPath, "")
}

func LoadWithModel(configPath, model string) (*Config, string, error) {
	cfg := defaultConfig()
	if configPath == "" {
		configPath = os.Getenv("EMYS_DEMO_CONFIG")
	}
	explicit := configPath != ""
	if !explicit {
		configPath = "./config/config_local.yaml"
	}
	data, err := os.ReadFile(configPath)
	if !explicit && os.IsNotExist(err) {
		if model != "" {
			return nil, "", fmt.Errorf("-model requires a corpus YAML; specify -config")
		}
		return &cfg, "defaults", nil
	}
	if err != nil {
		return nil, "", fmt.Errorf("open config: %w", err)
	}
	cfg.DocumentsPath, cfg.FTS.Persistence.Path, cfg.Semantic.Persistence.Path = "", "", ""
	if model != "" {
		if err := checkProfileConflicts(data); err != nil {
			return nil, "", fmt.Errorf("config %q: %w", configPath, err)
		}
		cfg.Semantic.Enabled = true
	}
	if err := decodeYAML(data, configPath, &cfg); err != nil {
		return nil, "", err
	}
	if model != "" {
		if !cfg.Semantic.Enabled {
			return nil, "", fmt.Errorf("-model conflicts with semantic.enabled: false")
		}
		if cfg.DataDir == "" {
			return nil, "", fmt.Errorf("-model requires data_dir in the corpus YAML")
		}
		cfg.Semantic.ModelProfile, err = loadProfile(configPath, model)
		if err != nil {
			return nil, "", err
		}
		cfg.Semantic.Model = model
		cfg.ModelScoped = true
	}
	if cfg.DataDir != "" {
		if cfg.DocumentsPath != "" || cfg.FTS.Persistence.Path != "" || cfg.Semantic.Persistence.Path != "" {
			return nil, "", fmt.Errorf("use data_dir or individual documents_path and persistence paths, not both")
		}
		if !cfg.ModelScoped {
			cfg.SetCorpusPaths(cfg.DataDir)
		}
	}
	if err := validateConfig(&cfg); err != nil {
		return nil, "", err
	}
	return &cfg, configPath, nil
}

// SetCorpusPaths binds all stores to one directory without changing the base DataDir.
func (cfg *Config) SetCorpusPaths(dir string) {
	cfg.DocumentsPath = filepath.Join(dir, "documents.jsonl")
	cfg.FTS.Persistence.Path = filepath.Join(dir, "fts")
	cfg.Semantic.Persistence.Path = filepath.Join(dir, "semantic")
}

func defaultConfig() Config {
	return Config{
		DumpPath:      "./testdata/cities.xml",
		DocumentsPath: "./data/cities/documents.jsonl",
		FTS: FTSConfig{
			Index:  "slicedradix",
			KeyGen: "word",
			Scorer: "none",
			Filter: "ribbon",
			Persistence: PersistenceConfig{
				Enabled:        true,
				Format:         "snapshot",
				Access:         "file",
				Path:           "./data/cities/fts",
				SaveOnBuild:    true,
				BufferSize:     1048576,
				FlushThreshold: 262144,
				SyncFile:       true,
			},
			Compaction: CompactionConfig{
				LoadFactor: 0,
				AutoCheck:  true,
			},
			Bloom: BloomConfig{
				ExpectedItems: 1000000,
				BitsPerItem:   20,
				K:             14,
			},
			Cuckoo: CuckooConfig{
				BucketCount: 327680,
				BucketSize:  4,
				MaxKicks:    500,
			},
			Ribbon: RibbonConfig{
				ExpectedItems: 1000000,
				ExtraCells:    250000,
				WindowSize:    16,
				Seed:          0,
				MaxAttempts:   50,
			},
			Pipeline: PipelineConfig{
				Preset:      "custom",
				Lowercase:   true,
				StopwordsEN: true,
				StopwordsRU: false,
				StemEN:      true,
				StemRU:      false,
				MinLength:   3,
			},
		},
		Semantic: SemanticConfig{
			Compaction:          SemanticCompactionConfig{Mode: "full"},
			Workers:             2,
			EmbedBatch:          32,
			CheckpointDocuments: 25_000,
			MaxLiveVectors:      1_000_000,
			Build:               SemanticBuildConfig{MaxNeighbors: 16, EfConstruction: 128},
			Search: SemanticSearchConfig{
				EfSearch: 96,
			},
			Persistence: SemanticPersistenceConfig{
				Enabled:      true,
				Path:         "./data/cities/semantic",
				SaveOnBuild:  true,
				MaxFileBytes: 1 << 30,
				MaxLoadBytes: 8 << 30,
			},
		},
	}
}

func validateConfig(cfg *Config) error {
	defaults := defaultConfig()

	if cfg.DumpPath == "" {
		cfg.DumpPath = defaults.DumpPath
	}
	// Profile paths stay unset until the server confirms the model contract.
	if !cfg.ModelScoped {
		if cfg.DocumentsPath == "" {
			cfg.DocumentsPath = defaults.DocumentsPath
		}
		if cfg.FTS.Persistence.Path == "" {
			cfg.FTS.Persistence.Path = defaults.FTS.Persistence.Path
		}
		if cfg.Semantic.Persistence.Path == "" {
			cfg.Semantic.Persistence.Path = defaults.Semantic.Persistence.Path
		}
	}
	if c := cfg.Semantic.Chunking; c != nil {
		if err := c.Config().Validate(); err != nil {
			return fmt.Errorf("semantic.chunking: %w", err)
		}
	}
	if cfg.MaxDocuments < 0 {
		return fmt.Errorf("max_documents must be >= 0")
	}

	if cfg.FTS.Index == "" {
		cfg.FTS.Index = defaults.FTS.Index
	}

	if cfg.FTS.KeyGen == "" {
		cfg.FTS.KeyGen = defaults.FTS.KeyGen
	}

	if cfg.FTS.Scorer == "" {
		cfg.FTS.Scorer = defaults.FTS.Scorer
	}
	if cfg.FTS.RankProfile.configured() && cfg.FTS.RankProfile.Name == "" {
		cfg.FTS.RankProfile.Name = "demo"
	}

	if cfg.FTS.Filter == "" {
		cfg.FTS.Filter = defaults.FTS.Filter
	}

	if cfg.FTS.Persistence.Format == "" {
		cfg.FTS.Persistence.Format = defaults.FTS.Persistence.Format
	}

	if cfg.FTS.Persistence.Access == "" {
		cfg.FTS.Persistence.Access = defaults.FTS.Persistence.Access
	}

	if cfg.FTS.Persistence.BufferSize <= 0 {
		cfg.FTS.Persistence.BufferSize = defaults.FTS.Persistence.BufferSize
	}

	if cfg.FTS.Persistence.FlushThreshold <= 0 {
		cfg.FTS.Persistence.FlushThreshold = defaults.FTS.Persistence.FlushThreshold
	}

	if cfg.FTS.Pipeline.MinLength <= 0 {
		cfg.FTS.Pipeline.MinLength = defaults.FTS.Pipeline.MinLength
	}
	if cfg.FTS.Pipeline.Preset == "" {
		cfg.FTS.Pipeline.Preset = defaults.FTS.Pipeline.Preset
	}

	if cfg.Semantic.Dimensions < 0 || cfg.Semantic.ContextTokens < 0 {
		return fmt.Errorf("semantic.dimensions and semantic.context_tokens must be non-negative")
	}
	if cfg.Semantic.Workers <= 0 {
		cfg.Semantic.Workers = defaults.Semantic.Workers
	}
	if cfg.Semantic.DocumentBatch < 0 {
		return fmt.Errorf("semantic.document_batch must be non-negative")
	}
	if cfg.Semantic.EmbedBatch < 0 || cfg.Semantic.EmbedBatch > 1024 {
		return fmt.Errorf("semantic.embed_batch must be between 1 and 1024 or zero for automatic selection")
	}
	if cfg.Semantic.EmbedBatch == 0 {
		cfg.Semantic.EmbedBatch = defaults.Semantic.EmbedBatch
	}
	if cfg.Semantic.CheckpointDocuments <= 0 {
		cfg.Semantic.CheckpointDocuments = defaults.Semantic.CheckpointDocuments
	}
	if cfg.Semantic.MaxLiveVectors <= 0 {
		cfg.Semantic.MaxLiveVectors = defaults.Semantic.MaxLiveVectors
	}
	build := &cfg.Semantic.Build
	if build.MaxNeighbors == 0 {
		build.MaxNeighbors = defaults.Semantic.Build.MaxNeighbors
	}
	if build.EfConstruction == 0 {
		build.EfConstruction = max(defaults.Semantic.Build.EfConstruction, build.MaxNeighbors)
	}
	if err := (hnsw.BuildConfig{MaxNeighbors: build.MaxNeighbors, EfConstruction: build.EfConstruction}).Validate(); err != nil {
		return fmt.Errorf("semantic build: max_neighbors=%d ef_construction=%d: %w", build.MaxNeighbors, build.EfConstruction, err)
	}
	if cfg.Semantic.Search.EfSearch < 0 {
		return fmt.Errorf("semantic search ef_search must be >= 0")
	}
	if cfg.Semantic.Search.EfSearch == 0 {
		cfg.Semantic.Search.EfSearch = defaults.Semantic.Search.EfSearch
	}
	if cfg.Semantic.Persistence.MaxFileBytes == 0 {
		cfg.Semantic.Persistence.MaxFileBytes = defaults.Semantic.Persistence.MaxFileBytes
	}
	if cfg.Semantic.Persistence.MaxLoadBytes == 0 {
		cfg.Semantic.Persistence.MaxLoadBytes = defaults.Semantic.Persistence.MaxLoadBytes
	}
	if cfg.Semantic.Persistence.MaxLoadBytes < cfg.Semantic.Persistence.MaxFileBytes {
		return fmt.Errorf("semantic persistence max_load_bytes must be at least max_file_bytes")
	}
	c := &cfg.Semantic.Compaction
	if c.Mode == "" {
		c.Mode = "full"
	} // Existing configurations requested full maintenance.
	if c.Mode != "full" && c.Mode != "policy" {
		return fmt.Errorf("semantic compaction mode must be full or policy")
	}
	if c.Mode == "full" && (c.MergeSegmentThreshold != 0 || c.StaleRowThreshold != 0 || c.MaxRebuildRows != 0) {
		return fmt.Errorf("semantic compaction thresholds and rebuild cap require policy mode")
	}
	if c.MergeSegmentThreshold < 0 || c.MergeSegmentThreshold == 1 || c.StaleRowThreshold < 0 || c.MaxRebuildRows < 0 || c.RetainGenerations < 0 {
		return fmt.Errorf("invalid semantic compaction thresholds or retention")
	}
	if cfg.Semantic.Compaction.Enabled {
		if !cfg.Semantic.Enabled {
			return fmt.Errorf("semantic compaction requires semantic search to be enabled")
		}
		if !cfg.Semantic.Persistence.Enabled {
			return fmt.Errorf("semantic compaction requires persistence to be enabled")
		}
		if !cfg.Semantic.Persistence.SaveOnBuild {
			return fmt.Errorf("semantic compaction requires persistence.save_on_build to be true")
		}
	}

	if cfg.FTS.Compaction.LoadFactor < 0 || cfg.FTS.Compaction.LoadFactor > 1 {
		return fmt.Errorf("compaction load_factor must be in range [0..1]")
	}
	switch cfg.FTS.Index {
	case "slicedradix", "hamt", "flat":
	default:
		return fmt.Errorf("unknown index type: %s", cfg.FTS.Index)
	}

	switch cfg.FTS.KeyGen {
	case "word":
	default:
		return fmt.Errorf("unknown keygen type: %s", cfg.FTS.KeyGen)
	}

	switch cfg.FTS.Scorer {
	case "none", "bm25", "tfidf":
	default:
		return fmt.Errorf("unknown scorer type: %s", cfg.FTS.Scorer)
	}

	if err := validateRankProfile(cfg.FTS.RankProfile, cfg.FTS.Scorer); err != nil {
		return err
	}

	switch cfg.FTS.Pipeline.Preset {
	case "custom", "observability":
	default:
		return fmt.Errorf("unknown pipeline preset: %s", cfg.FTS.Pipeline.Preset)
	}

	switch cfg.FTS.Filter {
	case "none", "bloom", "cuckoo", "ribbon":
	default:
		return fmt.Errorf("unknown filter type: %s", cfg.FTS.Filter)
	}

	switch cfg.FTS.Persistence.Format {
	case "snapshot", "segment":
	default:
		return fmt.Errorf("unknown persistence format: %s", cfg.FTS.Persistence.Format)
	}

	switch cfg.FTS.Persistence.Access {
	case "file", "mmap":
	default:
		return fmt.Errorf("unknown persistence access: %s", cfg.FTS.Persistence.Access)
	}

	if cfg.FTS.Persistence.Format == "snapshot" && cfg.FTS.Persistence.Access != "file" {
		return fmt.Errorf("snapshot persistence supports only file access")
	}

	if cfg.FTS.Cuckoo.BucketCount <= 0 {
		return fmt.Errorf("cuckoo bucket_count must be > 0")
	}

	if cfg.FTS.Cuckoo.BucketSize <= 0 {
		return fmt.Errorf("cuckoo bucket_size must be > 0")
	}

	if cfg.FTS.Cuckoo.MaxKicks < 0 {
		return fmt.Errorf("cuckoo max_kicks must be >= 0")
	}

	if cfg.FTS.Filter == "ribbon" {
		if cfg.FTS.Ribbon.ExpectedItems == 0 {
			return fmt.Errorf("ribbon expected_items must be > 0")
		}

		if cfg.FTS.Ribbon.WindowSize == 0 || cfg.FTS.Ribbon.WindowSize > 32 {
			return fmt.Errorf("ribbon window_size must be in range [1..32]")
		}

		if cfg.FTS.Ribbon.MaxAttempts == 0 {
			return fmt.Errorf("ribbon max_attempts must be > 0")
		}
	}

	return nil
}

func validateRankProfile(profile RankProfileConfig, scorer string) error {
	if !profile.configured() {
		return nil
	}
	if scorer == "none" {
		return fmt.Errorf("rank_profile requires fts.scorer to be bm25 or tfidf")
	}
	if err := validateFieldWeights(profile.FieldWeights); err != nil {
		return err
	}
	return validateQueryTypeWeights(profile.QueryTypeWeights)
}

func validateFieldWeights(weights map[string]float64) error {
	for field, weight := range weights {
		if field == "" {
			return fmt.Errorf("rank_profile field_weights contains an empty field name")
		}
		switch field {
		case "title", "abstract":
		default:
			return fmt.Errorf("rank_profile field_weights contains unsupported field %q", field)
		}
		if weight < 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
			return fmt.Errorf("rank_profile field %q has invalid weight %v", field, weight)
		}
	}
	return nil
}

func validateQueryTypeWeights(weights QueryTypeWeightsConfig) error {
	queryTypeWeights := []struct {
		name   string
		weight float64
	}{
		{name: "term", weight: weights.Term},
		{name: "prefix", weight: weights.Prefix},
		{name: "phrase", weight: weights.Phrase},
		{name: "near_phrase", weight: weights.NearPhrase},
	}
	for _, queryType := range queryTypeWeights {
		if queryType.weight < 0 || math.IsNaN(queryType.weight) || math.IsInf(queryType.weight, 0) {
			return fmt.Errorf("rank_profile query type %q has invalid weight %v", queryType.name, queryType.weight)
		}
	}
	return nil
}

func (p RankProfileConfig) configured() bool {
	return len(p.FieldWeights) > 0 || p.QueryTypeWeights != (QueryTypeWeightsConfig{})
}
