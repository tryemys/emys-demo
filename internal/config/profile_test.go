package config

import (
	"flag"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestProfileFlags(t *testing.T) {
	dir, err := filepath.Abs("../../config")
	if err != nil {
		t.Fatal(err)
	}
	t.Chdir(t.TempDir())
	t.Setenv("EMYS_DEMO_CONFIG", filepath.Join(dir, "cities.yaml"))
	for _, tc := range []struct {
		name, corpus, id, doc, query string
	}{
		{"Nomic via env", "cities.yaml", "nomic-embed-text", "search_document: ", "search_query: "},
		{"BGE via env", "cities.yaml", "bge-m3", "", ""},
		{"Nomic via flag", "wikipedia.yaml", "nomic-embed-text", "search_document: ", "search_query: "},
		{"BGE via flag", "wikipedia.yaml", "bge-m3", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fs := flag.NewFlagSet("demo", flag.ContinueOnError)
			path, model := RegisterFlags(fs)
			wantPath := filepath.Join(dir, tc.corpus)
			var args []string
			if tc.corpus != "cities.yaml" {
				args = append(args, "-config", wantPath)
			}
			args = append(args, "-model", tc.id)
			if err := fs.Parse(args); err != nil {
				t.Fatal(err)
			}
			cfg, source, err := LoadWithModel(*path, *model)
			if err != nil {
				t.Fatal(err)
			}
			s := cfg.Semantic
			if source != wantPath || !cfg.ModelScoped || !s.Enabled || s.Model != tc.id ||
				s.Dimensions != 0 || s.ContextTokens != 0 || s.DocumentPrefix != tc.doc || s.QueryPrefix != tc.query {
				t.Fatalf("source=%s semantic=%+v", source, s)
			}
			base, _, err := Load(wantPath)
			if err != nil {
				t.Fatal(err)
			}
			if s.LlamaRevision != "" {
				t.Fatalf("expected snapshot discovery, got explicit revision %q", s.LlamaRevision)
			}
			base.Semantic.Persistence.Path = ""
			s.Model = ""
			s.ModelProfile = ModelProfile{}
			if !reflect.DeepEqual(s, base.Semantic) {
				t.Fatalf("profile changed corpus settings: %+v", s)
			}
		})
	}
}

func TestProfileRelativeToCorpus(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "models"), 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "corpus.yaml")
	if err := os.WriteFile(path, []byte("data_dir: output\n"), 0600); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(dir, "models", "org%2Fencoder%3AF16.yaml")
	if err := os.WriteFile(file, []byte("dimensions: 384\n"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ name, cwd, source string }{
		{"beside corpus", dir, "corpus.yaml"},
		{"outside corpus", t.TempDir(), path},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Chdir(tc.cwd)
			cfg, _, err := LoadWithModel(tc.source, "org/encoder:F16")
			if err != nil {
				t.Fatal(err)
			}
			if !cfg.Semantic.Enabled || cfg.Semantic.Model != "org/encoder:F16" || cfg.Semantic.Dimensions != 384 || cfg.DataDir != "output" {
				t.Fatalf("unexpected profile: %+v", cfg)
			}
		})
	}
}

func TestModelWithoutProfileDirectory(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "corpus.yaml")
	if err := os.WriteFile(path, []byte("data_dir: output\n"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, _, err := LoadWithModel(path, "org/encoder-v1.5:F16")
	if err != nil || !cfg.ModelScoped || cfg.Semantic.Model != "org/encoder-v1.5:F16" || cfg.Semantic.ModelProfile != (ModelProfile{}) {
		t.Fatalf("model without overrides: %+v, %v", cfg, err)
	}
}

func TestProfileRequiresCorpusRoot(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct{ name, yaml string }{
		{"missing root", "semantic: {enabled: true}"},
		{"documents", "data_dir: output\ndocuments_path: docs"},
		{"fts", "data_dir: output\nfts: {persistence: {path: fts}}"},
		{"semantic", "data_dir: output\nsemantic: {persistence: {path: semantic}}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(dir, "corpus.yaml")
			if err := os.WriteFile(path, []byte(tc.yaml), 0600); err != nil {
				t.Fatal(err)
			}
			if _, _, err := LoadWithModel(path, "test"); err == nil || !strings.Contains(err.Error(), "data_dir") {
				t.Fatalf("expected data_dir error, got %v", err)
			}
		})
	}
}

func TestProfileInvalidNames(t *testing.T) {
	for _, name := range []string{"", ".", "..", "../bge", "a/../b", `a\b`, "/tmp/model", `C:\model`, "a b", "модель"} {
		t.Run(name, func(t *testing.T) {
			fs := flag.NewFlagSet("demo", flag.ContinueOnError)
			fs.SetOutput(io.Discard)
			RegisterFlags(fs)
			if err := fs.Parse([]string{"-model", name}); err == nil {
				t.Fatalf("accepted -model %q", name)
			}
		})
	}
}

func TestProfileErrors(t *testing.T) {
	const valid = "llama_revision: v1\n"
	for _, tc := range []struct {
		name, semantic, profile, want string
	}{
		{"disabled", "enabled: false", valid, "semantic.enabled: false"},
		{"explicit empty prefixes", `document_prefix: "", query_prefix: ""`, valid, "semantic.document_prefix, semantic.query_prefix"},
		{"explicit zeroes", "dimensions: 0, context_tokens: 0", valid, "semantic.dimensions, semantic.context_tokens"},
		{"inline identity", "model: encoder, llama_revision: v1", valid, "semantic.model, semantic.llama_revision"},
		{"model override", "", "model: other", "field model"},
		{"typo", "", valid + "query_prefx: test", "query_prefx"},
		{"wrong revision key", "", "revision: v1", "field revision"},
		{"corpus option", "", valid + "workers: 8", "field workers"},
		{"multiple documents", "", valid + "---\n" + valid, "single YAML document"},
		{"whitespace revision", "", "llama_revision: '  '", "llama_revision"},
		{"invalid dimensions", "", valid + "dimensions: -1", "non-negative"},
		{"invalid context", "", valid + "context_tokens: -1", "non-negative"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.Mkdir(filepath.Join(dir, "models"), 0700); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(dir, "corpus.yaml")
			data := "data_dir: output\nsemantic: {" + tc.semantic + "}\n"
			if err := os.WriteFile(path, []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
			if tc.profile != "" {
				if err := os.WriteFile(filepath.Join(dir, "models", "custom.yaml"), []byte(tc.profile), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if _, _, err := LoadWithModel(path, "custom"); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}
