# Inference engine

`lexis-engine` runs resident models through the pinned llama.cpp. Every build
compiles the C++ layer in [`csrc/`](csrc/) and links it statically.

## Interfaces

| Trait or type | Role |
|---|---|
| `AsrModel` | A resident speech model: its `limits()`, a `validate_context` check that runs no audio, and `session()` for one dictation. |
| `AsrSession` | Exclusive scope of one dictation. Encoder state is reused only inside it. A failed or cancelled call closes it. |
| `AsrEngine` | One-shot `transcribe`, implemented by every model and by an open session. |
| `ProofreadEngine` | One independent completion for a system and user message pair. |
| `Control` | Deadline and cancellation predicate checked between model operations (and mid-graph on backends that poll the llama.cpp abort callback, such as CPU). |

Two models implement them today:

- `Cohere` loads a Cohere Transcribe decoder and its audio encoder. Its prompt layout, language identifiers and draft
  verification are in [`csrc/cohere.cpp`](csrc/cohere.cpp). A request can also
  carry a `TermBias`, which raises the scores of the tokens that spell a term.
  The prefix tree is in [`csrc/context_biasing.h`](csrc/context_biasing.h),
  adapted from NeMo-Speech.cpp. A zero strength builds no tree, so the output
  is the one of the unbiased decoder.
- `ChatModel` loads any GGUF chat model that embeds a chat template and has
  the architecture named in `ChatOptions`. It decodes greedily, optionally
  checking a draft of the answer in the same pass as the prompt. It keeps the
  system message and the leading context of the user message evaluated between
  requests, until `forget`. Pure-attention architectures
  roll back the attention KV cache; recurrent and hybrid architectures also
  require recurrent-state rollback support in llama.cpp, otherwise loading with
  `speculative` fails and it must be disabled.

`MockAsr` and `MockProofreader` are deterministic doubles for tests. They
need a test build or the `test-support` feature.

Bounds such as the longest segment or the largest token budget belong to each
model. Rust reads them from the C++ layer through `lexis_cohere_get_limits`
and `lexis_chat_get_limits` rather than hardcoding model limits (only the
term-bias validation caps in `src/asr.rs` mirror the engine's bounds).

## Add a model

1. Write its C++ file and header in `csrc/`, following
   [`lexis_engine.h`](csrc/lexis_engine.h) for statuses, errors and the
   control callback, and add the file to [`CMakeLists.txt`](CMakeLists.txt).
2. Bind it in a private `src/ffi_*.rs` module.
3. Implement the crate's `Backend` trait and `AsrModel` for a speech model, or
   `ProofreadEngine` for a text model.

The server only depends on the traits, apart from the concrete model loaders in `server/src/speech.rs`,
`server/src/proofread.rs` and `server/src/service/resident.rs`.

## Ownership and cancellation

One owner thread opens, uses and releases each model. The public Rust types
never expose raw pointers. The C interface borrows validated inputs and the
control callback for one synchronous call. The C++ layer owns its output until
the next call, and Rust copies the result while holding exclusive access.
Exceptions become status codes. The callback catches panics and latches
cancellation. Checks happen between model operations and, on backends that poll llama.cpp's
abort callback (such as CPU), between graph nodes; a GPU kernel already in
flight can still finish before the call returns.

Only the private `ffi` module can use unsafe Rust. Error text from the C++
layer can contain paths or prompt fragments, so Rust keeps the status
category and drops the message.

## Build

Use Rust 1.100, CMake 3.24 or newer and a C++17 compiler. Cargo configures a
CPU build from the `engine/llama.cpp` submodule, pinned at
`6790357d4f99d81e3ead72b4e7f64e33467d6066`. Keep that checkout pristine,
including untracked and ignored files. CMake checks the revision and the
clean tree before every build.

```bash
git submodule update --init engine/llama.cpp
cargo test --locked -p lexis-engine
```

Without a model, the tests cover the session and cancellation logic with the
doubles, and the load failures of both models through the real C interface.
The C++ term-biasing unit tests (`lexis_bias_test`, both Release and ASan/UBSan)
are built and run by `./scripts/check-cpu`.

For a GPU build, configure a CMake tree with CUDA and point Cargo at it. Use
a separate build directory per checkout. The
[Docker image](../docs/usage.md#build-and-start-the-server) does the same.

```bash
export LEXIS_NATIVE_DIR="$PWD/target/native"
cmake -S engine -B "$LEXIS_NATIVE_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$PWD/engine/llama.cpp" -DCMAKE_CUDA_ARCHITECTURES=121a-real
cargo build --locked -p lexis-server
```

The build links CUDA only. Treat the llama.cpp checkout, the build directory
and the weights as trusted. Tests that need a GPU and weights are listed in
[server/tests/README.md](../server/tests/README.md#gpu-tests).
