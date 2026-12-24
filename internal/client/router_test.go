package client

import (
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestProfileRouter(t *testing.T) {
	testProfileWorkflow(t, true)
}

func TestProfileSnapshotRevision(t *testing.T) {
	const commit = "0188c9bf409793f810680a5a431e7b899c46104c"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = fmt.Fprint(w, `{"data":[{"id":"encoder","status":{"value":"loaded"},"meta":{"n_embd":2,"n_ctx":512}}]}`)
		case "/props":
			if r.URL.Query().Get("model") != "encoder" || r.URL.Query().Get("autoload") != "false" {
				t.Errorf("unexpected router request: %s", r.URL)
			}
			_, _ = fmt.Fprintf(w, `{"model_alias":"encoder","model_path":"/cache/models--org--encoder/snapshots/%s/model.gguf"}`, commit)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	cfg := profileConfig(t, server.URL)
	cfg.Semantic.LlamaRevision = ""
	resolved, provider, err := resolveCorpus(t.Context(), slog.Default(), *cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := provider.Model().Revision, "hf:org/encoder@"+commit+"/model.gguf"; got != want {
		t.Fatalf("revision = %q, want %q", got, want)
	}
	cfg.Semantic.LlamaRevision = provider.Model().Revision
	explicit, _, err := resolveCorpus(t.Context(), slog.Default(), *cfg)
	if err != nil || explicit.DocumentsPath != resolved.DocumentsPath {
		t.Fatalf("same resolved revision selected a different corpus: %v, %v", explicit, err)
	}
}
