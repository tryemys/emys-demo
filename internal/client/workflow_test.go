package client

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys-demo/internal/corpus"
	"github.com/tryemys/emys/v2/pkg/semantic/index"
)

func writeDump(t *testing.T, path string, titles ...string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w := gzip.NewWriter(f)
	_, _ = fmt.Fprint(w, "<feed>")
	for _, title := range titles {
		_, _ = fmt.Fprintf(w, "<doc><title>%s</title><url>https://example.org/%s</url><abstract>Visit %s city.</abstract></doc>", title, title, title)
	}
	_, _ = fmt.Fprint(w, "<doc><title></title></doc></feed>")
	if err := errors.Join(w.Close(), f.Close()); err != nil {
		t.Fatal(err)
	}
}

func workflowConfig(t *testing.T) *config.Config {
	t.Helper()
	root := t.TempDir()
	path := filepath.Join(root, "config.yaml")
	if err := os.WriteFile(path, []byte("fts:\n  filter: none\n"), 0600); err != nil {
		t.Fatal(err)
	}
	c, _, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	c.DumpPath = filepath.Join(root, "wiki.gz")
	c.DocumentsPath = filepath.Join(root, "documents.jsonl")
	c.FTS.Persistence.Path = filepath.Join(root, "fts")
	c.Semantic.Persistence.Path = filepath.Join(root, "semantic")
	c.Semantic.LlamaURL = "http://127.0.0.1:1"
	c.Semantic.CheckpointDocuments = 2
	writeDump(t, c.DumpPath, "London", "Paris", "Rome")
	return c
}

func TestCitiesLexicalOnly(t *testing.T) {
	xml, err := os.ReadFile(filepath.Join("..", "..", "testdata", "cities.xml"))
	if err != nil {
		t.Fatal(err)
	}
	t.Chdir(t.TempDir())
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("lexical-only workflow contacted %s", r.URL)
		http.Error(w, "unexpected request", http.StatusBadRequest)
	}))
	defer server.Close()
	if err := os.Mkdir("config", 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join("config", "cities.yaml")
	data := "dump_path: cities.xml\ndata_dir: data/cities\nsemantic:\n  enabled: false\n  llama_url: " + server.URL + "\n"
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	load := func() *config.Config {
		t.Helper()
		cfg, _, err := config.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	ctx, log := t.Context(), slog.Default()
	if err := Build(ctx, log, load()); err == nil {
		t.Fatal("build succeeded without XML")
	}
	if _, err := os.Stat("data"); !os.IsNotExist(err) {
		t.Fatalf("expected no output before loading XML, stat: %v", err)
	}
	if err := os.WriteFile("cities.xml", xml, 0600); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := Build(ctx, log, load()); err != nil {
			t.Fatal(err)
		}
		for _, file := range []string{"documents.jsonl", "documents.jsonl.state.json", "fts/index.fidx"} {
			if _, err := os.Stat(filepath.Join("data", "cities", file)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := os.Remove("cities.xml"); err != nil {
		t.Fatal(err)
	}
	engine, docs, err := openSearch(ctx, log, load())
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 6 || engine.SemanticEnabled() {
		t.Fatalf("documents=%d semantic=%t", len(docs), engine.SemanticEnabled())
	}
	result, err := engine.SearchText(ctx, "Kyoto", 10)
	if err != nil || len(result.ResultData) != 1 || docs[result.ResultData[0].ID].Title != "Kyoto" {
		t.Fatalf("search without XML: %+v %v", result, err)
	}
	if _, err := os.Stat("data/cities/semantic"); !os.IsNotExist(err) {
		t.Fatalf("unexpected semantic store, stat: %v", err)
	}
}

func TestDirectServerIdentity(t *testing.T) {
	cfg, _, err := config.LoadWithModel(filepath.Join("..", "..", "config", "cities.yaml"), "bge-m3")
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("unexpected request: %s", r.URL)
			http.NotFound(w, r)
			return
		}
		_, _ = fmt.Fprint(w, `{"data":[{"id":"bge-m3","meta":{"n_embd":1024,"n_ctx":4096}}]}`)
	}))
	defer server.Close()
	cfg.Semantic.LlamaURL = server.URL
	cfg.Semantic.LlamaRevision = "local-v1"
	provider, err := connect(t.Context(), cfg.Semantic)
	if err != nil {
		t.Fatal(err)
	}
	if model := provider.Model(); model.ID != "llama.cpp/bge-m3" || model.Revision != cfg.Semantic.LlamaRevision {
		t.Fatalf("unexpected model identity: %+v", model)
	}
}

func TestSearchWithoutDump(t *testing.T) {
	for _, format := range []string{"snapshot", "segment"} {
		t.Run(format, func(t *testing.T) {
			cfg := workflowConfig(t)
			cfg.FTS.Persistence.Format = format
			ctx, log := t.Context(), slog.Default()
			if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "cmd/build") {
				t.Fatalf("missing corpus: %v", err)
			}
			if err := Build(ctx, log, cfg); err != nil {
				t.Fatal(err)
			}
			if err := os.Rename(cfg.DumpPath, cfg.DumpPath+".away"); err != nil {
				t.Fatal(err)
			}
			engine, docs, err := openSearch(ctx, log, cfg)
			if err != nil || len(docs) != 3 || engine.SemanticEnabled() {
				t.Fatalf("open: %v documents=%d", err, len(docs))
			}
			result, err := engine.SearchText(ctx, "London", 10)
			if err != nil || len(result.ResultData) != 1 {
				t.Fatalf("syntax: %+v %v", result, err)
			}
			doc := docs[result.ResultData[0].ID]
			if doc.Title != "London" || doc.URL != "https://example.org/London" || doc.Abstract != "Visit London city." {
				t.Fatalf("wrong display document: %+v", doc)
			}
			plain, err := engine.SearchTerm(ctx, "London", 10)
			if err != nil || len(plain.ResultData) != 1 || plain.ResultData[0].ID != doc.ID {
				t.Fatalf("plain: %+v %v", plain, err)
			}
			if err := os.WriteFile(cfg.DocumentsPath, []byte(`{"id":"other","title":"London"}`), 0600); err != nil {
				t.Fatal(err)
			}
			if _, _, err := openSearch(ctx, log, cfg); err == nil {
				t.Fatal("accepted substituted documents")
			}
			if err := os.Rename(cfg.DumpPath+".away", cfg.DumpPath); err != nil {
				t.Fatal(err)
			}
			if err := Build(ctx, log, cfg); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(cfg.FTS.Persistence.Path, "index.fidx"), []byte("wrong"), 0600); err != nil {
				t.Fatal(err)
			}
			if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "lexical files changed") {
				t.Fatalf("lexical substitution: %v", err)
			}
		})
	}
}

func TestResumeAndReopen(t *testing.T) {
	cfg := workflowConfig(t)
	ctx, log := t.Context(), slog.Default()
	var documents, queries atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"encoder","meta":{"n_embd":2,"n_ctx":512}}]}`)
		case "/v1/embeddings":
			var body struct {
				Input []string
				Model string
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Input) == 0 {
				t.Errorf("bad embed: %+v %v", body, err)
				http.Error(w, "bad input", http.StatusBadRequest)
				return
			}
			if body.Input[0] == "city" {
				queries.Add(1)
			} else if documents.Add(int32(len(body.Input))) == 3 {
				http.Error(w, "interrupted", http.StatusServiceUnavailable)
				return
			}
			rows := make([]map[string]any, len(body.Input))
			for i := range rows {
				rows[i] = map[string]any{"index": i, "embedding": []float32{1, 0}}
			}
			if err := json.NewEncoder(w).Encode(map[string]any{"model": body.Model, "data": rows}); err != nil {
				t.Error(err)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	cfg.Semantic.Enabled = true
	cfg.Semantic.LlamaURL = server.URL
	cfg.Semantic.LlamaRevision = "v1"
	cfg.Semantic.Chunking = &config.ChunkingConfig{TargetBytes: 120, MaxBytes: 150, OverlapBytes: 20}
	if err := Build(ctx, log, cfg); err == nil || documents.Load() != 3 {
		t.Fatalf("expected provider interruption: %v calls=%d", err, documents.Load())
	}
	if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "incomplete") {
		t.Fatalf("partial search: %v", err)
	}
	unmanaged := *cfg
	unmanaged.FTS.Persistence.Path += "-other"
	unmanaged.DocumentsPath += "-other"
	if err := Build(ctx, log, &unmanaged); err == nil || !strings.Contains(err.Error(), "without preparation metadata") {
		t.Fatalf("expected rejection of partial unmanaged index: %v", err)
	}
	writeDump(t, cfg.DumpPath, "London", "Paris", "Tokyo")
	if err := Build(ctx, log, cfg); err == nil || documents.Load() != 3 {
		t.Fatalf("accepted modified source: %v", err)
	}
	writeDump(t, cfg.DumpPath, "London", "Paris", "Rome")
	if err := Build(ctx, log, cfg); err != nil || documents.Load() != 4 {
		t.Fatalf("resume: %v calls=%d", err, documents.Load())
	}
	changed := *cfg
	changed.Semantic.Chunking = &config.ChunkingConfig{TargetBytes: 150, MaxBytes: 180}
	if err := Build(ctx, log, &changed); err == nil || !strings.Contains(err.Error(), "chunking") {
		t.Fatalf("changed chunking: %v", err)
	}
	cfg.Semantic.Chunking = nil // A reopen must use the persisted byte window.
	state, err := corpus.ReadState(cfg.DocumentsPath)
	if err != nil || !state.Ready || state.Generation.ID != 3 {
		t.Fatalf("publication: %+v %v", state, err)
	}
	if err := os.Remove(cfg.DocumentsPath); err != nil {
		t.Fatal(err)
	}
	if err := Build(ctx, log, cfg); err != nil || documents.Load() != 4 {
		t.Fatalf("restore display file: %v", err)
	}
	unmanaged.Semantic.Persistence.SaveOnBuild = false
	if err := Build(ctx, log, &unmanaged); err == nil || !strings.Contains(err.Error(), "without preparation metadata") || documents.Load() != 4 {
		t.Fatalf("expected rejection of complete unmanaged index: %v", err)
	}
	if err := os.Remove(cfg.DumpPath); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		engine, _, err := openSearch(ctx, log, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := engine.SearchSemantic(ctx, "city", 2); err != nil {
			t.Fatal(err)
		}
	}
	info, err := index.Inspect(ctx, cfg.Semantic.Persistence.Path, index.Limits{})
	if err != nil || info.Generation != state.Generation || documents.Load() != 4 || queries.Load() != 2 {
		t.Fatalf("reopen: %v generation=%d doc=%d query=%d", err, info.Generation.ID, documents.Load(), queries.Load())
	}
	if info.Pipeline.Chunking.MaxBytes != 150 || info.Pipeline.Model.ContextTokens != 512 {
		t.Fatalf("unexpected pipeline: %+v", info.Pipeline)
	}
	wrong := state
	wrong.Generation.ManifestHash[0] ^= 1
	if err := wrong.Save(cfg.DocumentsPath); err != nil {
		t.Fatal(err)
	}
	if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "generation") {
		t.Fatalf("same-generation substitution: %v", err)
	}
	if err := state.Save(cfg.DocumentsPath); err != nil {
		t.Fatal(err)
	}
	cfg.Semantic.LlamaRevision = "v2"
	if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "revision") {
		t.Fatalf("revision mismatch: %v", err)
	}
	server.Close()
	if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "llama.cpp") {
		t.Fatalf("unavailable provider: %v", err)
	}
	cfg.Semantic.Enabled = false
	if _, _, err := openSearch(ctx, log, cfg); err != nil {
		t.Fatalf("lexical fallback without llama-server: %v", err)
	}
}

func TestBuildRejectsIncompleteData(t *testing.T) {
	cfg := workflowConfig(t)
	log := slog.Default()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := Build(ctx, log, cfg); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled: %v", err)
	}
	writeDump(t, cfg.DumpPath)
	if err := Build(t.Context(), log, cfg); err == nil {
		t.Fatal("empty corpus accepted")
	}
	writeDump(t, cfg.DumpPath, "Paris")
	if err := Build(t.Context(), log, cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(cfg.DocumentsPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(cfg.DocumentsPath, 0700); err != nil {
		t.Fatal(err)
	}
	if err := Build(t.Context(), log, cfg); err == nil {
		t.Fatal("publication over directory succeeded")
	}
	if s, err := corpus.ReadState(cfg.DocumentsPath); err != nil || s.Ready {
		t.Fatalf("wrong ready state after failed write: %+v %v", s, err)
	}
}
