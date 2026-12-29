# Server tests

## Behaviour snapshots

[`behavior/`](behavior/) runs the dictation logic on deterministic inputs:
prompts and profiles, protected literals, segmentation, sentence boundaries,
progressive proofreading, sessions and trace records. [`server_cli.rs`](server_cli.rs)
checks CLI argument, language-pack and config rejection before loading a model,
and unit tests in [`src/service/wire.rs`](../src/service/wire.rs) cover complete
wire sessions.

Tables of expected results live in [`golden/`](golden/), one JSON file per
area. Most inputs stay in the test code (`boundaries.json` also draws cases
from [`fixtures/boundary_inputs.json`](fixtures/boundary_inputs.json)). After
an intended behaviour change, regenerate the files and review their diff like
code:

```bash
LEXIS_BLESS=1 cargo test --locked -p lexis-server
git diff server/tests/golden
```

Without `LEXIS_BLESS=1`, a mismatch fails and names the first differing value.

## Fixtures

[`fixtures/`](fixtures/) holds multilingual sentence, boundary, replacement and
literal cases (several JSON files include expected splits or rejections
alongside inputs), plus the term lists and samples used by the GPU tests.

## GPU tests

`gpu_*.rs` need a GPU, model files and a prepared replay directory. They are
ignored by default and never run in the CPU gate.

| Variable | Content |
|---|---|
| `LEXIS_NATIVE_DIR` | CMake tree of the engine [configured with CUDA](../../engine/README.md#build) |
| `LEXIS_MODEL_DIR` | Directory with `cohere-decoder-bf16.gguf` and `cohere-mmproj-bf16.gguf` |
| `LEXIS_PROOFREADER` | Chat GGUF used for proofreading |
| `LEXIS_REPLAY` | Prepared recordings and expected digests (`0.pcm`, `7.pcm`, `cohere.json`, `qwen.json`) |

`cohere.json` holds SHA-256 digests of transcripts from the configured Cohere
model with default dictionary biasing. Clip 7 must be a short sentence that
proofreading leaves unchanged. Record its digests again after changing the
speech model or its biasing. `qwen.json` holds the built-in French correction
prompt and SHA-256 digests for recorded proofreading cases; update it if that
prompt or the proofreader model changes. `gpu_proofreader` does not require
`LEXIS_MODEL_DIR`, and its prefill test runs with `LEXIS_PROOFREADER` alone.

```bash
cargo test --locked -p lexis-server --test gpu_dictation --test gpu_proofreader \
    --test gpu_websocket -- --ignored --test-threads=1
```

The replay directory comes from a private corpus, so these tests are not
reproducible from this repository alone.
