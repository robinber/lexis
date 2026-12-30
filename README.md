# Lexis

Local voice dictation with per-session dictionaries. A macOS Rust CLI
(`lexis-cli`) streams 16 kHz PCM16 audio to `lexis-server` over WebSocket.
The server runs a speech model through llama.cpp on an NVIDIA GPU and
favours the terms of the dictionary while decoding. An optional chat model
proofreads the transcript.

Lexis is a research prototype. The speech engine supports Cohere Transcribe 2
and proofreading has been run with Qwen3.5-4B. Both were validated on one
DGX Spark with French speech. Model weights are not included.

[Setup, tuning & protocol](docs/usage.md) · [Dictionary biasing: what we measured](docs/dictionary-biasing.md) · [Inference engine](engine/README.md) · [Tests](server/tests/README.md)

## Architecture

[`docker/start.sh`](docker/start.sh) runs the server image on the GPU host as
the `lexis-server` container, published on loopback port 8765. On the Mac,
[`scripts/lexis`](scripts/lexis) opens an SSH tunnel to that container and
runs the client.

```text
Mac                                      GPU host
lexis-cli ──── PCM16 + terms ────────► lexis-server (one active session)
      ▲                                     │
      │                                session and cancellation
      ├──── previews and commits ───── speech model via llama.cpp
      └──── raw and final text ─────── optional proofreader in the same process
```

| Component | Role |
|---|---|
| [`client/`](client/) (`lexis-cli`) | macOS CLI for microphone capture through FFmpeg or real-time WAV replay, dictionary flags and terminal previews. |
| [`server/`](server/) (`lexis-server`) | WebSocket server: one session at a time, segmentation, previews, progressive proofreading and cancellation. |
| [`engine/`](engine/README.md) (`lexis-engine`) | Inference library over llama.cpp: speech and chat models behind small traits. |
| [`protocol/`](protocol/) (`lexis-protocol`) | Limits, identifiers and wire event types shared by the server and its clients. |
| [`resources/languages/`](resources/languages/) | One JSON writing pack per language: prompts, field names and sentence rules. |
| [`docker/`](docker/) | Multi-stage [`Dockerfile`](docker/Dockerfile) and [host launcher](docker/start.sh). |
| [`scripts/`](scripts/) | [Mac launcher](scripts/lexis) and the [CPU gate](scripts/check-cpu). |
| [`examples/`](examples/) | Sample [dictionary](examples/terminal.txt), [profiles](examples/profiles.json), [tuning file](examples/config.json) and optional [Bloop launchers](examples/bloop/README.md). |

The server takes its language from `--language` and a writing pack, its
models from the files given at startup, and every tuned value from
[one configuration](docs/usage.md#tuning). Model-specific code is confined to
the engine and the server's speech and proofreading loaders.

## Quickstart

### 1. Build and start the server on the GPU host

Use Docker BuildKit, the NVIDIA container runtime and the
[converted GGUF files](docs/usage.md#build-and-start-the-server). Set absolute
paths on the GPU host. Transcription alone needs the decoder, the audio
encoder and the language.

```bash
docker build --target native -t lexis:native -f docker/Dockerfile .
LEXIS_MODEL=/models/cohere-decoder-bf16.gguf \
LEXIS_MMPROJ=/models/cohere-mmproj-bf16.gguf \
LEXIS_LANGUAGE=fr \
bash docker/start.sh
```

Add `LEXIS_PROOFREADER` for proofreading and
`LEXIS_CONFIG` for a [tuning file](docs/usage.md#tuning). French is the only
bundled writing pack. Use `LEXIS_LANGUAGE_PACK` to supply
[another one](docs/usage.md#writing-resources).

### 2. Connect from the Mac

Install Rust 1.100.0 and FFmpeg for microphone capture. Replace `gpu-host`
with your SSH alias.

```bash
mkdir -p .local
printf '%s\n' gpu-host > .local/host
cargo build --release --locked -p lexis-cli
./scripts/lexis start
./scripts/lexis --mic --profile terminal --dictionary examples/terminal.txt
./scripts/lexis stop
```

Speak after “Microphone active.” Press **Ctrl+C** to finish. Add
`--correction` when a proofreader is loaded. See [usage](docs/usage.md) for
WAV replay.

## Checks

Initialize the `engine/llama.cpp` submodule once
(`git submodule update --init engine/llama.cpp`), then run `./scripts/check-cpu`
with the pinned Rust toolchain, CMake, a C++17 compiler, cargo-deny and
shellcheck. It needs no GPU and no weights. Expected results of the behaviour
tests live in JSON snapshots that
[one command regenerates](server/tests/README.md).

## Security and limitations

- **Single active session**: `lexis-server` admits one dictation session at a time and rejects concurrent clients while busy.
- **Host-loopback publication, no auth/TLS**: Inside the container `lexis-server` listens on `0.0.0.0:8765` without authentication or TLS (while requiring a loopback `Host` header and rejecting browser `Origin` headers), and [`docker/start.sh`](docker/start.sh) publishes on host loopback. Keep that loopback binding and use SSH on a trusted host.
- **Logical session isolation**: Dropped or cancelled sessions abort active work and discard queued audio, drafts, transcripts, session dictionaries and replacement pairs before the next session opens. Model state can persist in GPU memory until the container stops. Run a dedicated server per trusted user.
- **External weights**: Speech and proofreading weights are not bundled in this repository.

## License

Lexis code and documentation are licensed under the [Apache License, Version 2.0](LICENSE) (matching `Cargo.toml`). External model weights and third-party datasets remain subject to their own licenses.

The term biasing tree in [`engine/csrc/`](engine/csrc/) is adapted from [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, under the same license.
