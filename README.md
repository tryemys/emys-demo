# Emys Demo

Explore [Emys](https://github.com/tryemys/emys) in a terminal. Search
[six city descriptions](testdata/cities.xml) with keywords or query syntax,
then add a local embedding model to compare natural-language results.

## Run

Install Go 1.25 or newer. The default lexical search needs only Go and a terminal.

```sh
git clone https://github.com/tryemys/emys-demo.git
cd emys-demo
go run ./cmd/build
go run ./cmd/search
```

Type `canals AND gondolas` and press **Enter** to find Venice. Press
**Ctrl+C** to exit. The index stays in `data/cities/`; rerun just `search`
next time. Run all commands below from the repository root.

## Semantic search: two models on one server

Install llama.cpp (`brew install llama.cpp` on macOS). The commands below
were tested with build 13368. Use two terminals in the demo root.
For a single BGE model without a router, see
[Direct server](#direct-server).

### Terminal 1: start the router

Stop any direct server on port 8080 first. Run from the repository root:

```sh
export LLAMA_CACHE="$PWD/models/hf"
llama-server --models-preset ./config/llamacpp/models.ini --models-max 1 --host 127.0.0.1 --port 8080
```

The router registers the models in [models.ini](config/llamacpp/models.ini)
at startup. On first use it downloads only the requested model from Hugging
Face into `models/hf/` (~1.33 GiB for both). The cache survives restarts.
To run without network access, keep the same `LLAMA_CACHE` and add `--offline`
to the server command once the models you need are cached.

Emys reads the loaded route's `/props` and derives
`hf:owner/repo@commit/file.gguf` from the snapshot path. Neither model needs
a manual `llama_revision`. This identifies the snapshot, not the file's SHA-256.

### Terminal 2: build and switch models

Run one command at a time. In each `search`, press **Ctrl+T** twice for
semantic mode, type `Where can I swim in hot springs in winter?`, then press
**Enter**. Exit with **Ctrl+C** before the next command. Leave the server running.

```sh
go run ./cmd/build -config ./config/cities.yaml -model bge-m3
go run ./cmd/search -config ./config/cities.yaml -model bge-m3
go run ./cmd/build -config ./config/cities.yaml -model nomic-embed-text
go run ./cmd/search -config ./config/cities.yaml -model nomic-embed-text
go run ./cmd/search -config ./config/cities.yaml -model bge-m3
```

The last command reopens the BGE index. `search` needs the server and the
saved corpus, but not the source XML. Check the `Embedding model ready` log
for the resolved model, revision and index path.

### Use an existing server or add a model

Set `semantic.llama_url` in [cities.yaml](config/cities.yaml) to the server
base URL without `/v1`. Skip terminal 1 if that server already exposes the
model. Check its [route IDs](#check-the-router).

Pass the exact server ID to `-model` for both commands, for example
`-model my-org/encoder:F16`. Emys discovers dimensions, slot context and
the Hugging Face revision. No YAML is needed for BGE-M3. To register a new
route on your own router, add it to `config/llamacpp/models.ini` and restart
the server once. Switching registered routes needs no restart.

For model-specific settings the demo looks for `models/<ID>.yaml` **beside
the corpus YAML**. For example, [nomic-embed-text.yaml](config/models/nomic-embed-text.yaml)
supplies the prefixes Nomic requires, including the trailing spaces:

```yaml
document_prefix: "search_document: "
query_prefix: "search_query: "
```

Use the same ID as the filename, escaping `/` as `%2F` and `:` as `%3A`
(`my-org%2Fencoder%3AF16.yaml`). Omit `model` from this file. Optional
`dimensions` and `context_tokens` check expected values. For a standalone
GGUF set `llama_revision` as described below.

### Alternative: pinned local GGUFs

For reproducible downloads at specific commits, use these files instead of
automatic downloads. Skip any file you already have.

```sh
mkdir -p models
curl -fL --retry 2 --remove-on-error -o models/bge-m3.gguf \
  https://huggingface.co/gpustack/bge-m3-GGUF/resolve/2d48f1737679ad900d5c26c5aad5410e9c70fdca/bge-m3-FP16.gguf
curl -fL --retry 2 --remove-on-error -o models/nomic-embed-text-v1.5.gguf \
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/0188c9bf409793f810680a5a431e7b899c46104c/nomic-embed-text-v1.5.f16.gguf
```

Verify both files before serving them. On Linux, `sha256sum -c` also works
in place of `shasum -a 256 -c`. Both lines should report `OK`.

```sh
shasum -a 256 -c <<'EOF'
daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c  models/bge-m3.gguf
f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb  models/nomic-embed-text-v1.5.gguf
EOF
```

For this alternative, replace `hf-repo` and `hf-file` in each INI section
with the corresponding `model` line below. Paths are relative to the
server's working directory. Keep the shared `[*]` settings.

```ini
[bge-m3]
model = ./models/bge-m3.gguf
[nomic-embed-text]
model = ./models/nomic-embed-text-v1.5.gguf
```

For each standalone file set `llama_revision: "sha256:<verified digest>"`
in `config/models/bge-m3.yaml` (create it) and `config/models/nomic-embed-text.yaml`
respectively, then run the server command above.
An explicit revision skips `/props`. Update it when weights, pooling or
tokenization change. The same file with an `hf:` revision and a `sha256:`
revision has two different index identities.

### Check the router

In another terminal, inspect the available routes:

```sh
curl -fsS http://127.0.0.1:8080/v1/models
```

| Optional settings | Exact server ID (`data[].id`) | Dimensions | Tokens per slot |
|---|---|---:|---:|
| None | `bge-m3` | 1024 | 2048 |
| [Prefixes](config/models/nomic-embed-text.yaml) | `nomic-embed-text` | 768 | 2048 |

The router can also list cache-derived IDs. Use the exact preset IDs above.
Both routes start `unloaded`. With default autoload, the first embedding
request loads the selected model; `--models-max 1` evicts the other one.
No manual warm-up is required. After a request, check `meta.n_ctx` and
`meta.n_embd` on the loaded route. `context_length` can differ from the
actual slot size. Switching BGE → Nomic → BGE worked without a restart.

Nomic uses `search_document: ` and `search_query: `, including the final
space. The semantic pipeline adds them automatically.

The cities preset uses one slot per model. Both models accepted a single
2048-token input and rejected 2049 tokens on the tested build. Count prefixes
and special tokens in that limit. `batch-size` and `ubatch-size` are logical
and physical token limits; `semantic.embed_batch` counts texts per request.

## Try it

Press **Ctrl+T** to switch modes and **Enter** to search.

| Mode | Query | What to look for |
|---|---|---|
| Syntax | `canals AND gondolas` | Venice matches both words. |
| Plain | `gondolas` | Find a term in the abstract. |
| Semantic | `Where can I swim in hot springs in winter?` | Reykjavik mentions geothermal pools. Ranking depends on the model. |

Use **Tab** to focus the result limit or the results, **↑/↓** to scroll,
and **Ctrl+C** to exit. Semantic results show cosine distance (lower is closer).

## Wikipedia and checkpoints

Supply a Wikipedia Abstracts XML or XML.gz file with `<doc>` entries containing
`<title>`, `<url>` and `<abstract>`. Set `dump_path` in
[wikipedia.yaml](config/wikipedia.yaml) to your copy. The example filename
`data/enwiki-latest-abstract1.xml.gz` is a local convention; the Wikimedia
`latest` directory no longer lists this file. A full MediaWiki page dump
uses a different XML schema.

With the router running, copy `config/wikipedia.yaml`
to `config/wiki-sample.yaml`. Change `data_dir` to `./data/wiki-sample`,
`max_documents` to `20` and `semantic.checkpoint_documents` to `8`.

```sh
go run ./cmd/build -config ./config/wiki-sample.yaml -model nomic-embed-text
go run ./cmd/search -config ./config/wiki-sample.yaml -model nomic-embed-text
```

For 20 eligible documents, `Semantic index saved` appears at 8, 16 and 20.
If interrupted, rerun the same build with the same input. The demo rereads
the XML and skips document IDs committed in `CURRENT`. Work since the last
commit is repeated, even if embedding requests succeeded. Search is available
only after `Corpus ready`. On a sample of 20 English Wikipedia extracts in
Abstracts format, both models resumed after the second checkpoint with
`committed_documents=16 remaining_documents=4`.

For the full file use `-config ./config/wikipedia.yaml` with the chosen
`-model`. The full shard was not run in this check. `max_documents: 0`
reads the entire file. The lexical index builds separately.

| `semantic` key | Example | Meaning |
|---|---:|---|
| `workers` | 2 | Concurrent document groups |
| `document_batch` | 32 | Documents per worker group; defaults to `embed_batch` |
| `embed_batch` | 32 | Texts per HTTP request; one document can produce several chunks |
| `checkpoint_documents` | 25000 | Documents per durable commit, plus a final partial group |

## Direct server

Stop the router first. Download and verify the [pinned BGE file](#alternative-pinned-local-ggufs)
and start the server:

```sh
llama-server -m ./models/bge-m3.gguf --embedding \
  --alias bge-local \
  --host 127.0.0.1 --port 8080 --parallel 24 --ctx-size 98304 \
  --batch-size 4096 --ubatch-size 4096
```

This BGE setup splits 98304 tokens over 24 slots. The server accepted a
batch of 32 short texts and a single 4096-token input. A 4097-token input
exceeded the physical batch. Keep the smaller router preset for cities;
the BGE slot settings have not been tested with Nomic.

In another terminal, create `config/models/bge-local.yaml` for the verified
file. The `bge-local` alias keeps its explicit revision separate from the
router's `bge-m3` settings.

```yaml
llama_revision: "sha256:daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c"
dimensions: 1024
context_tokens: 4096
```

```sh
go run ./cmd/build -config ./config/cities.yaml -model bge-local
go run ./cmd/search -config ./config/cities.yaml -model bge-local
```

For a Wikipedia shard use `-config ./config/wikipedia.yaml -model bge-local`. On macOS,
prefix long builds with `caffeinate -i` to prevent idle sleep.

## Configuration

Dump and storage paths in YAML are relative to the working directory.
Configuration precedence: `-config`, `EMYS_DEMO_CONFIG`,
`./config/config_local.yaml`, built-in defaults. Explicit missing files and
unknown keys are errors. To tune indexing, copy a corpus YAML beside the
original, choose a fresh `data_dir` and merge these settings into it:

```yaml
fts:
  index: slicedradix
  scorer: bm25
  rank_profile:
    name: title-boost
    field_weights: {title: 1.5}
  persistence:
    format: segment
    access: mmap
semantic:
  build: {max_neighbors: 16, ef_construction: 128}
  search: {ef_search: 200}
  compaction:
    enabled: true
    mode: policy
    merge_segment_threshold: 4
    prune: true
    retain_generations: 2
```

- BGE-M3 uses no prefixes. For other models, set `document_prefix` and `query_prefix` in the profile
  if needed. The default splitter uses the model context as a byte-window heuristic.
  Override `semantic.chunking` with `target_bytes`, `max_bytes` and `overlap_bytes`.
  Bytes exclude prefixes and do not guarantee a token count. Reopening retains
  the stored splitter; `build` rejects conflicting explicit settings.
- Use `fts.pipeline.preset: custom` for Wikipedia or `observability` for technical
  identifiers. Custom filter settings apply only to `custom`. See the
  [index comparison](https://github.com/tryemys/emys#choosing-an-index).
- `semantic.build` controls graph construction. You can change `search.ef_search`
  and `persistence.quantize` at open time. Raise `ef_search` from 96 to 200
  to explore more candidates. Int8 changes in-memory scoring, not disk vectors.

### Storage

With `-model`, both commands resolve the model before selecting
`<data_dir>/models/<safe-id>-<sha256>/`. Each directory contains its own
documents, preparation state, lexical index and semantic index. Budget disk
space for a full copy per model. The directory key covers the resolved ID,
revision, dimensions, slot context and both prefixes. Changing the server
port does not change it. Use `data_dir` alone in the
corpus YAML; individual output paths cannot be combined with `-model`.
Do not pass `-model` alongside inline model fields or `semantic.enabled: false`.

Keep `documents.jsonl`, its `.state.json`, `fts/` and `semantic/` together.
Preserve file timestamps when copying: preparation metadata binds the corpus,
lexical file metadata, settings and semantic generation. With separate paths,
keep the display file outside both indexes. Enable persistence and `save_on_build`
for new builds. For older indexes or missing preparation metadata, run
`build` with a fresh `data_dir`. The demo does not import existing indexes.

### Semantic compaction

`build` optionally compacts after the last commit. `mode: policy` runs at
most one pass. `merge_segment_threshold` counts segments, `stale_row_threshold`
counts obsolete rows in one segment and `max_rebuild_rows` caps live rows
rebuilt. Zero disables the corresponding threshold or cap. `mode: full`
accepts no thresholds and merges all segments unless already clean and singular.

Checkpoint pruning keeps at least two generations when available. Final
`prune: true` reloads and verifies `CURRENT` even after a skipped pass, then
keeps `retain_generations` including `CURRENT`. A prune error does not undo
a commit. Size limits and recovery are covered in [semantic persistence](https://github.com/tryemys/emys#semantic-persistence).

## Troubleshooting

- Missing display file? Rerun `build` with the original XML, config and model ID.
  `search` requires a ready corpus; it never finishes a partial build.
- Connection or model error? Check the server URL and `/v1/models`. If `/props`
  does not expose a Hugging Face snapshot, set `llama_revision` in the model
  profile or `semantic.llama_revision` in a single-file config.
- Slow first request? The embedding probe may trigger a download. The demo
  allows up to 15 minutes per llama-server HTTP request. Check the server
  logs and `status.value` in `/v1/models`. With
  `--no-models-autoload`, load the route on the server first. **Ctrl+C**
  cancels a pending command. If `--offline` fails on a missing model,
  restart without it and retry the command.
- Changed a profile's model contract? Run `build` for the newly selected
  directory. For different input documents, chunking or incompatible build
  settings, change `data_dir` and build a separate corpus.

## Code guide

The demo uses the public `github.com/tryemys/emys/v2` packages, including
`github.com/tryemys/emys/v2/integrations/llamacpp`. Go downloads the Emys
version pinned in [go.mod](go.mod). The tests include a local fake router
and require neither llama-server nor model files.

```sh
go test -race ./...
go build -o bin/ ./cmd/...
./bin/build
./bin/search
```

1. [Build](internal/client/build.go) loads documents and builds the
   [lexical fields](internal/client/indexing.go) and [semantic vectors](internal/client/semantic.go).
2. [Search](internal/client/search.go) opens the saved indexes and loads
   titles, URLs and abstracts from `documents.jsonl`.
3. [The client adapter](internal/client/app_ui.go) translates library results
   for the [Bubble Tea CUI](internal/adapters/cui/).

## License

[MIT](LICENSE)
