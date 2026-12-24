package client

import (
	"bytes"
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
	"time"

	"github.com/tryemys/emys-demo/internal/config"
)

func profileConfig(t *testing.T, url string) *config.Config {
	t.Helper()
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "models"), 0700); err != nil {
		t.Fatal(err)
	}
	dump := filepath.Join(dir, "cities.gz")
	writeDump(t, dump, "London")
	path := filepath.Join(dir, "corpus.yaml")
	data := fmt.Sprintf("dump_path: %q\ndata_dir: %q\nfts: {filter: none}\nsemantic: {llama_url: %q}\n",
		dump, filepath.Join(dir, "output"), url)
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	const profile = `llama_revision: v1
dimensions: 2
context_tokens: 512
document_prefix: "search_document: "
query_prefix: "search_query: "
`
	if err := os.WriteFile(filepath.Join(dir, "models", "encoder.yaml"), []byte(profile), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, _, err := config.LoadWithModel(path, "encoder")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestProfileDirectServer(t *testing.T) {
	testProfileWorkflow(t, false)
}

func testProfileWorkflow(t *testing.T, router bool) {
	t.Helper()
	var lookups, documents, queries atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "GET /v1/models":
			n := lookups.Add(1)
			models := `{"id":"encoder","meta":{"n_embd":2,"n_ctx":512}}`
			if router {
				const other = `{"id":"other","meta":{"n_embd":2,"n_ctx":512}}`
				if n%2 == 1 {
					models = other + "," + models
				} else {
					models += "," + other
				}
			}
			_, _ = fmt.Fprintf(w, `{"data":[%s]}`, models)
		case "POST /v1/embeddings":
			var body struct {
				Model string
				Input []string
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model != "encoder" || len(body.Input) != 1 {
				t.Errorf("unexpected request: %+v, %v", body, err)
				http.Error(w, "bad request", http.StatusBadRequest)
				return
			}
			switch body.Input[0] {
			case "search_document: London\nVisit London city.":
				documents.Add(1)
			case "search_query: city":
				queries.Add(1)
			default:
				t.Errorf("unexpected embedding input %q", body.Input[0])
			}
			_, _ = fmt.Fprint(w, `{"model":"encoder","data":[{"index":0,"embedding":[1,0]}]}`)
		default:
			t.Errorf("unexpected request %s %s", r.Method, r.URL)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	for _, tc := range []struct {
		name, model, want string
		dimensions, ctx   int
	}{
		{"unknown alias", "missing", "missing", 2, 512},
		{"wrong width", "encoder", "dimensions", 3, 512},
		{"wrong window", "encoder", "context_tokens", 2, 1024},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := profileConfig(t, server.URL)
			cfg.Semantic.Model = tc.model
			cfg.Semantic.Dimensions = tc.dimensions
			cfg.Semantic.ContextTokens = tc.ctx
			err := Build(t.Context(), slog.Default(), cfg)
			if err == nil || !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), tc.model) {
				t.Fatalf("build error = %v, want model and %s", err, tc.want)
			}
			if _, err := os.Stat(cfg.DataDir); !os.IsNotExist(err) {
				t.Fatalf("failed model discovery touched the corpus: %v", err)
			}
		})
	}

	cfg := profileConfig(t, server.URL)
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	ctx := t.Context()
	if _, _, err := openSearch(ctx, log, cfg); err == nil || !strings.Contains(err.Error(), "cmd/build -model encoder") {
		t.Fatalf("missing profile build hint: %v", err)
	}
	if _, err := os.Stat(cfg.DataDir); !os.IsNotExist(err) {
		t.Fatalf("search created a corpus: %v", err)
	}
	lookups.Store(0)
	if err := Build(ctx, log, cfg); err != nil {
		t.Fatal(err)
	}
	if lookups.Load() != 1 || documents.Load() != 1 {
		t.Fatalf("build: lookups=%d documents=%d", lookups.Load(), documents.Load())
	}
	engine, _, err := openSearch(ctx, log, cfg)
	if err != nil {
		t.Fatal(err)
	}
	result, err := engine.SearchSemantic(ctx, "city", 1)
	if err != nil || len(result.ResultData) != 1 || lookups.Load() != 2 || queries.Load() != 1 {
		t.Fatalf("search: %v result=%+v lookups=%d queries=%d", err, result, lookups.Load(), queries.Load())
	}
	for _, field := range []string{"model=encoder", "id=llama.cpp/encoder", "revision=v1", "dimensions=2", "context_tokens=512", "path="} {
		if !strings.Contains(logs.String(), field) {
			t.Errorf("missing %q in logs: %s", field, logs.String())
		}
	}
}

func TestCancelProfileDiscovery(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cancel()
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
			t.Error("discovery request outlived its canceled context")
		}
	}))
	defer server.Close()
	cfg := profileConfig(t, server.URL)
	if err := Build(ctx, slog.Default(), cfg); !errors.Is(err, context.Canceled) {
		t.Fatalf("build error = %v, want cancellation", err)
	}
	if _, err := os.Stat(cfg.DataDir); !os.IsNotExist(err) {
		t.Fatalf("canceled discovery touched the corpus: %v", err)
	}
}
