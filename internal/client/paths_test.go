package client

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tryemys/emys-demo/internal/config"
	"github.com/tryemys/emys-demo/internal/corpus"
	"github.com/tryemys/emys/v2/pkg/embedding"
)

func TestModelDirName(t *testing.T) {
	base := embedding.Model{
		ID: "llama.cpp/encoder", Revision: "v1", Dimensions: 2, ContextTokens: 512,
		DocumentPrefix: "search_document: ", QueryPrefix: "search_query: ",
	}
	// Pin the on-disk layout independently of the current Go struct definitions.
	const want = "encoder-03d8eb19f280488c6ce9960f17b256af2bc48e81257ff8a949b3318256d1ee39"
	if got, err := modelDirName(base); err != nil || got != want {
		t.Fatalf("model directory = %q, %v; want %q", got, err, want)
	}
	validName := regexp.MustCompile(`^[A-Za-z0-9_-]{1,32}-[a-f0-9]{64}$`)
	for _, tc := range []struct {
		name   string
		change func(*embedding.Model)
	}{
		{"id with same label", func(m *embedding.Model) { m.ID = "encoder" }},
		{"revision", func(m *embedding.Model) { m.Revision = "v2" }},
		{"dimensions", func(m *embedding.Model) { m.Dimensions++ }},
		{"context", func(m *embedding.Model) { m.ContextTokens++ }},
		{"document prefix", func(m *embedding.Model) { m.DocumentPrefix = "search_document:" }},
		{"query prefix", func(m *embedding.Model) { m.QueryPrefix = "search_query:" }},
		{"prefix boundary", func(m *embedding.Model) {
			m.DocumentPrefix += m.QueryPrefix
			m.QueryPrefix = ""
		}},
		{"unsafe id", func(m *embedding.Model) { m.ID = "../../org/encoder:F16\\" + strings.Repeat("x", 100) }},
		{"no ASCII label", func(m *embedding.Model) { m.ID = "llama.cpp/модель" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			changed := base
			tc.change(&changed)
			got, err := modelDirName(changed)
			if err != nil || got == want || !validName.MatchString(got) {
				t.Fatalf("invalid or unchanged directory %q: %v", got, err)
			}
		})
	}
}

func TestProfileIsolationAndResume(t *testing.T) {
	ctx, log := t.Context(), slog.Default()
	var attempts atomic.Int32
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"encoder","meta":{"n_embd":2,"n_ctx":512}}]}`)
		case "/v1/embeddings":
			var body struct{ Input []string }
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Input) != 1 {
				t.Errorf("expected a single input: %+v %v", body, err)
				http.Error(w, "bad input", http.StatusBadRequest)
				return
			}
			if strings.HasPrefix(body.Input[0], "search_document: ") && attempts.Add(1) == 2 {
				http.Error(w, "interrupted", http.StatusServiceUnavailable)
				return
			}
			_, _ = fmt.Fprint(w, `{"model":"encoder","data":[{"index":0,"embedding":[1,0]}]}`)
		default:
			http.NotFound(w, r)
		}
	})
	server := httptest.NewServer(handler)
	defer server.Close()
	a := profileConfig(t, server.URL)
	a.Semantic.CheckpointDocuments = 1
	writeDump(t, a.DumpPath, "London", "Rome")
	if err := Build(ctx, log, a); err == nil || attempts.Load() != 2 {
		t.Fatalf("expected failure after first checkpoint: %v, attempts=%d", err, attempts.Load())
	}
	if a.DocumentsPath != "" || a.Semantic.Persistence.Path != "" || a.FTS.Persistence.Path != "" {
		t.Fatal("build mutated the input configuration")
	}
	if _, _, err := openSearch(ctx, log, a); err == nil || !strings.Contains(err.Error(), "incomplete") {
		t.Fatalf("search accepted incomplete A: %v", err)
	}
	root := filepath.Join(a.DataDir, "models")
	entries, err := os.ReadDir(root)
	if err != nil || len(entries) != 1 {
		t.Fatalf("expected one profile directory: %v %v", entries, err)
	}
	dirA := filepath.Join(root, entries[0].Name())
	overlap := *a
	overlap.DumpPath = filepath.Join(dirA, "fts", "source.xml")
	if err := Build(ctx, log, &overlap); err == nil || !strings.Contains(err.Error(), "overlaps") {
		t.Fatalf("expected resolved path conflict before reading XML, got %v", err)
	}
	if _, _, err := openSearch(ctx, log, &overlap); err == nil || !strings.Contains(err.Error(), "overlaps") {
		t.Fatalf("expected resolved path conflict before opening index, got %v", err)
	}
	stamp := func(dir string) string {
		t.Helper()
		s, err := corpus.LexicalStamp(ctx, dir)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	beforeA := stamp(dirA)
	b := *a
	b.Semantic.LlamaRevision = "v2"
	if err := Build(ctx, log, &b); err != nil {
		t.Fatal(err)
	}
	if attempts.Load() != 4 || stamp(dirA) != beforeA {
		t.Fatal("building revision B reused or modified A")
	}
	entries, err = os.ReadDir(root)
	if err != nil || len(entries) != 2 {
		t.Fatalf("expected two profile directories: %v %v", entries, err)
	}
	for _, entry := range entries {
		dir := filepath.Join(root, entry.Name())
		if dir == dirA {
			continue
		}
		for _, path := range []string{"documents.jsonl", "documents.jsonl.state.json", "fts/index.fidx", "semantic/CURRENT"} {
			if _, err := os.Stat(filepath.Join(dir, path)); err != nil {
				t.Fatal(err)
			}
		}
	}

	// A different server port resolves to the original A.
	other := httptest.NewServer(handler)
	defer other.Close()
	resume := *a
	resume.Semantic.LlamaURL = other.URL
	resume.Semantic.Workers++
	resume.Semantic.ContextTokens = 0
	resume.Semantic.Dimensions = 0
	if err := Build(ctx, log, &resume); err != nil || attempts.Load() != 5 {
		t.Fatalf("expected only the remaining document of A: %v, attempts=%d", err, attempts.Load())
	}
	if err := os.Remove(a.DumpPath); err != nil {
		t.Fatal(err)
	}
	for _, cfg := range []*config.Config{a, &b, &resume} {
		engine, docs, err := openSearch(ctx, log, cfg)
		if err != nil || len(docs) != 2 {
			t.Fatalf("reopen %s without XML: %v, documents=%d", cfg.Semantic.Model, err, len(docs))
		}
		if result, err := engine.SearchSemantic(ctx, "city", 2); err != nil || len(result.ResultData) != 2 {
			t.Fatalf("search %s: %+v %v", cfg.Semantic.Model, result, err)
		}
	}
}
