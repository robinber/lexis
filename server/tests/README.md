# Server tests

## Behaviour snapshots

[`behavior/`](behavior/) runs the dictation logic on deterministic inputs:
prompts and profiles, protected literals, segmentation, sentence boundaries,
progressive proofreading, sessions and trace records. Unit tests in
`src/service/wire.rs` do the same for complete wire sessions.

Tables of expected results live in [`golden/`](golden/), one JSON file per
area. The inputs stay in the test code. After an intended behaviour change,
regenerate the files and review their diff like code:

```bash
LEXIS_BLESS=1 cargo test --locked -p lexis-server
git diff server/tests/golden
```

Without `LEXIS_BLESS`, a mismatch fails and names the first differing value.

## Fixtures

[`fixtures/`](fixtures/) holds test inputs only: multilingual sentence and
literal cases, and the term lists used by the GPU tests.

## GPU tests

`gpu_*.rs` need a GPU, model files and a prepared replay directory. They are
ignored by default and never run in the CPU gate.

| Variable | Content |
|---|---|
| `LEXIS_NATIVE_DIR` | CMake tree of the engine [configured with CUDA](../../engine/README.md#build) |
| `LEXIS_MODEL_DIR` | Directory with `cohere-decoder-bf16.gguf` and `cohere-mmproj-bf16.gguf` |
| `LEXIS_PROOFREADER` | Chat GGUF used for proofreading |
| `LEXIS_REPLAY` | Prepared recordings and expected digests (`0.pcm`, `7.pcm`, `cohere.json`, `qwen.json`) |

`cohere.json` holds SHA-256 digests of transcripts from the same models without
an adapter. Clip 7 must be a short sentence that proofreading leaves unchanged.
Record its digests again after changing the speech model or its biasing.

```bash
cargo test --locked -p lexis-server --test gpu_dictation --test gpu_proofreader \
    --test gpu_websocket -- --ignored --test-threads=1
```

The replay directory comes from a private corpus, so these tests are not
reproducible from this repository alone.
