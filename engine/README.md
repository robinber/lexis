# Native inference engine

The optional `native-gpu` feature builds the inference library and session
adapters. [Run the native server](../docs/usage.md#run-the-native-server)
with explicit model paths. The [native Docker build](../docs/usage.md#set-up-docker-on-the-spark)
uses this feature.

## Ownership and cancellation

One owner thread opens, uses and releases each model. The public Rust types
never expose raw pointers. The C ABI borrows validated inputs and the control
callback for one synchronous call. The C++ layer owns its output until the
next call. Rust copies the result while holding exclusive access. Exceptions
become status codes. The callback catches panics and latches cancellation.
Checks happen between native operations. A kernel in flight can finish before
the return to the caller.

Only the private `ffi` module in `lexis-engine` can use unsafe Rust, under
`native-gpu`. The client, server and search crates retain their workspace
prohibition. Default builds do not compile C++. Test doubles require a test
build or the explicit `test-support` feature. No new third-party Rust packages
are resolved. Tests use the existing Serde packages for input and SHA-256
for comparisons without printing transcripts. Native builds use the
MIT-licensed llama.cpp revision [pinned below](#reproduce-the-checks). CMake builds static
archives for the model code and links against the system CUDA runtime and
drivers. Treat the native checkout, build directory and weights as trusted.

## Cohere

`SpeechModel::load` warms both decoding modes before returning. Pass its
single-use decoder factory to `DictationSession::open`. The factory checks
the actual token budget before accepting a dictionary. On overflow, the
session can retry without profile additions. The caller supplies the language
code and writing context. The archived replay exercises French.

A session borrows one resident model. The encoder cache uses the exact input
samples and survives a change of terms. Growing audio requires a fresh encode
because the model normalizes features over the segment and its encoder can
attend to later frames. Quiet frames count toward the [preview interval](../docs/usage.md#streaming-behavior-and-worker-options).
`RetryDecoder::replace_terms` invalidates the text and draft. An invalid final
decode with terms gets one retry without them.

The native decoder checks a draft in one causal pass. It reads the packed
logits once per batch. Only the last prefix token and the draft inputs
produce rows, in that order. The decoder crops rejected tokens. If the
backend cannot crop the cache it replays the retained prefix against the
existing audio features. Closing or dropping a session clears the cache.
A fresh open resets it again. Change the adapter scale only between sessions.
Scale zero uses the base model.

## Reproduce the checks

Run the following commands at the repository root. The default CPU suite needs
no models or native checkout.

```bash
./scripts/check-cpu
cargo test --locked -p lexis-engine
```

For the native build use Rust 1.100, CMake 3.24 or newer, a C++17 compiler and
a dedicated checkout of the pinned upstream revision. Keep it immutable,
including untracked and ignored files. Cargo repeats the revision and clean
tree checks before invoking the native build. The Spark validation used
CUDA 13.0 and architecture 121. Use a separate build directory per checkout.
For CPU-only ABI checks, replace the architecture option with `-DGGML_CUDA=OFF`
and skip the model replays.

```bash
git -C "$LLAMA_CPP_DIR" rev-parse HEAD
# 6790357d4f99d81e3ead72b4e7f64e33467d6066
export LEXIS_NATIVE_DIR="$PWD/target/native"
cmake -S engine -B "$LEXIS_NATIVE_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" -DCMAKE_CUDA_ARCHITECTURES=121
cargo test --locked -p lexis-engine -p lexis-server --features native-gpu
```

The GPU replays below read a private research checkout and corpus, so only
maintainers can rerun them. Their results are reported as measured.
Set `LEXIS_RESEARCH` to an absolute path to that checkout.
To replay the GGUF study, follow
`research/experiments/2026-12-14-cohere-gguf-feasibility/replay.md` there and
set `LEXIS_MODEL_DIR` to the directory containing its three verified GGUFs,
`SPARK_BENCH_DIR` to the private corpus root and `LEXIS_REPLAY` to a new
directory outside this checkout. Keep that directory private and remove the
scratch copies after collecting the aggregate results. Run the GPU tests
serially with an idle worker.

```bash
python3 -B "$LEXIS_RESEARCH/engine/tests/prepare.py" "$SPARK_BENCH_DIR" "$LEXIS_REPLAY"
cargo test --locked -p lexis-engine --features native-gpu --test cohere \
  -- --ignored --nocapture --test-threads=1
```

On 2026-12-14 the Spark replay through Rust matched 40/40 whole GGUF
transcripts, 58/58 streamed outputs and 10/10 final PyTorch transcripts on
the streaming subset. It verified 367 tokens and cropped 35 drafts. For the
13 prefix cases the replay checks the archived lengths and available token
heads, special-token rejection and overflow. The whole-clip comparison with
PyTorch matched 39/40, including the same divergence on `no-level-JA` as
the original measurement archived with that study.
These are engine comparisons. No WebSocket or Bloop timing is inferred.

A separate replay of the earlier Python schedules
(`research/experiments/2026-12-14-python-reference/isolated_steps.jsonl`)
with suggestions matched 55/59 steps and 9/10 finals against CUDA graphs,
and 56/59 steps and 10/10 finals against eager execution. The two archived
Python modes already disagree on the remaining final. With empty suggestions
the graph comparison matched 57/59 steps and 10/10 finals. Keep both reference
modes when investigating differences in preview timing.

## Qwen proofreading

`NativeProofreader::load` opens Qwen3.5-4B Q4_K_M on a separate owner
thread. It uses the embedded Jinja template with thinking disabled, the
existing correction prompts, greedy sampling and libcommon's ngram-simple
drafts (n = 2, m = 32). The speculative state and model cache are local to
one request. The server validates completions and preserves protected values.
The progressive window can continue receiving speech while a correction runs.
A zero-capacity channel hands off one request to an available owner. Cancelled
callers wait for native work to finish before returning. A failed model is
reloaded without replaying the submitted text. Sessions that open during
recovery can continue with raw transcription.

The Qwen prefill follows the pinned llama-server's user-message and
end-of-prompt cuts. The chat template locates the last user message.
These batch boundaries affect greedy choices on the recurrent model even
when no prompt state is reused. The one-minute replay
(`research/experiments/2026-12-14-product-validation/README.md`) records
the failure and the checks against both sampling modes.

The isolated regression uses the public terms and example profile. Set
`LEXIS_QWEN` to the Qwen GGUF and keep the repository resources readable
at their build-time locations.

```bash
cargo test --locked -p lexis-server --features native-gpu --test native_qwen \
  -- --ignored --exact qwen_duration_block_14 --test-threads=1
```

### Reproduce the comparison

Use the Cohere preparation above and point `LEXIS_QWEN` to the GGUF with
SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`.
Run the first command in an isolated copy of the archived Python worker with
the repository root as the working directory, the model mounted read-only
and the pinned `/usr/local/bin/llama-server` available. It starts a private
loopback server and creates a new file in the private replay directory.
Wait for that process to exit before running native tests on the same GPU.

```bash
(cd "$LEXIS_RESEARCH" && python3 -B -m engine.tests.qwen_reference "$LEXIS_QWEN" "$LEXIS_REPLAY/qwen.json")
cargo test --locked -p lexis-server --features native-gpu --test native_qwen \
  -- --ignored --nocapture --test-threads=1
cargo test --locked -p lexis-server --features native-gpu --test native_dictation \
  -- --ignored --nocapture --test-threads=1
```

The 2026-12-14 Spark replay used one warmup per mode followed by the same
ten pilot clips in fixed order (nine distinct requests). It checks the Rust
prompts against Python and compares the validated text to the Python worker's
accepted response. Timing covers only the synchronous engine call.

| Mode | Exact text | Median time | Accepted draft tokens | Rollbacks |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 10/10 | 180.3 ms | 0/0 | 0 |
| Greedy with speculation | 10/10 | 105.6 ms | 57/179 | 8 |

Five independent cancellation signals after submission of the first batch
reached a synchronized return in 34.3–35.5 ms. This small, ordered sample measures
the engine alone. It cannot establish multilingual quality or predict
shortcut-to-insertion latency.

<details>
<summary>Ordered measurements in microseconds on GB10, CUDA 13.0.88</summary>

The isolated reference used image ID
`sha256:7cfb8d179f4b5d96ef7f9299d9d5a790d3f8715b6c93c3cbf6c90852f76f4c0e`.
Two independent reference runs produced the same prompts and output hashes.

```text
greedy      235081 208947 151645 136374 208780 221185 320031 63902 63579 151809
speculative 154568 106869 104234 100556 106458 136571 126194 68393 67611 104799
cancel      35462 34812 35524 35490 34300
```

</details>

The integration replay feeds ten repetitions of one 3.12-second excerpt
without waiting for real time. It checks the fixed-boundary transcripts,
early corrections, context fallback, protected commands and numbers. It
also holds a real Qwen reply before delivery, then explicitly cancels or
drops the session and immediately reuses its identifier with a different
dictionary. The new session must produce the exact expected command. The
WebSocket transport remains outside this replay.


## WebSocket verification

The CPU suite runs the HTTP server with a synchronous test decoder, including
failure and shutdown paths. A separate differential test compares Rust
`DictationSession` with the [recorded outputs](../server/tests/fixtures/README.md)
of the archived `serve.run_session`. It verifies each input and compares
all events across eight synthetic schedules. The producer waits for each expected
preview before supplying more audio. Only elapsed correction time is variable.

After preparing the private Cohere replay and setting `LEXIS_QWEN`, run the
opt-in CUDA socket test separately from other GPU workloads.

```bash
cargo test --locked -p lexis-server --features native-gpu --test bridge \
  native_websocket -- --ignored --nocapture --test-threads=1
```

On 2026-12-14 the Spark replay exercised a disconnect and an explicit cancel
after `raw`. Each replacement session used the same ID with different terms
and produced the exact new command through both ASR and Qwen. The standalone
Mac CLI also received previews and an accepted correction through an isolated
SSH forward. Bloop's `core_replay` adapter completed a synthetic clip with
correction disabled and enabled. These checks cover protocol compatibility.
They exclude the microphone, desktop shortcut and insertion into another app.
