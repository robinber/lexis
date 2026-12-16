# Lexis

Local voice dictation with per-session dictionaries. A macOS Rust CLI
(`lexis-cli`) streams 16 kHz PCM16 audio to `lexis-server` over WebSocket.
The server runs Cohere Transcribe 2 2B through llama.cpp on an NVIDIA GPU,
with an optional LoRA and optional Qwen3.5-4B proofreading.

Lexis is a research prototype. It has been validated on one DGX Spark with
French speech, and model weights are not included.

[Setup & protocol](docs/usage.md) · [Native engine](engine/README.md)

## Architecture

[`docker/start.sh`](docker/start.sh) runs the server image on the GPU host as
the `lexis-server` container, published on loopback port 8765. On the Mac,
[`scripts/lexis`](scripts/lexis) opens an SSH tunnel to that container and
runs the client.

```text
Mac                                      GPU host (DGX Spark)
lexis-cli / Bloop ── PCM16 + terms ──► lexis-server (one active session)
      ▲                                     │
      │                                Rust session and cancellation
      ├──── previews and commits ───── Cohere via llama.cpp + mtmd
      └──── raw and final text ─────── optional Qwen in the same process
```

| Component | Role |
|---|---|
| [`client/`](client/) (`lexis-cli`) | macOS Rust CLI for AVFoundation microphone capture (via FFmpeg) or real-time WAV replay, dictionary flags, and terminal previews. |
| [`server/`](server/) (`lexis-server`) | Rust WebSocket server enforcing single-session isolation, origin rejection, idle/drain timeouts, and cancellation cleanup. |
| [`engine/`](engine/README.md) (`lexis-engine`) | Inference library used directly by `lexis-server`: Rust owners over a C++ layer on the pinned llama.cpp submodule. |
| [`search/`](search/) (`lexis-search`) | Exact shared-prefix Rust CTC trie scorer for standalone acoustic dictionary experiments. |
| [`docker/`](docker/) | Multi-stage [`Dockerfile`](docker/Dockerfile) and [host launcher](docker/start.sh). |
| [`examples/`](examples/) | Sample [dictionary](examples/terminal.txt) and [profile](examples/profiles.json), and optional macOS [launchers](examples/bloop/README.md) for the `feat/core-dictation` test build of [Bloop](https://github.com/robinber/bloop). |

Training tools, archived measurements and their reproduction scripts are kept in private repositories.

## Quickstart

### 1. Build and start the server on the GPU host

Use Docker BuildKit, the NVIDIA container runtime and the
[converted GGUF files](docs/usage.md#build-and-start-the-server). Set absolute
paths on the GPU host. Base transcription only requires the decoder and audio
encoder.

```bash
docker build --target native -t lexis:native -f docker/Dockerfile .
LEXIS_MODEL=/models/cohere-decoder-bf16.gguf \
LEXIS_MMPROJ=/models/cohere-mmproj-bf16.gguf \
bash docker/start.sh
```

Add `LEXIS_ADAPTER` for a GGUF LoRA and `LEXIS_QWEN` for proofreading.
French is the only bundled language. Use `LEXIS_LANGUAGE_PACK` to customize
the [writing resources](docs/usage.md#writing-resources) with a local JSON file.
See [Docker setup](docs/usage.md#set-up-docker-on-the-spark) for every
option.

### 2. Connect from the Mac

Install Rust 1.100.0 and FFmpeg for microphone capture.
Replace `spark` with your SSH alias. Skip the host setup if already configured.

```bash
mkdir -p .local
printf '%s\n' spark > .local/host
cargo build --release --locked -p lexis-cli
./scripts/lexis start
./scripts/lexis --mic --profile terminal --dictionary examples/terminal.txt
./scripts/lexis stop
```

Speak after “Microphone active.” Press **Ctrl+C** to finish. Add
`--correction` when Qwen is loaded. See [usage](docs/usage.md) for WAV
replay and [Bloop](examples/bloop/README.md) for the menu bar integration.

## CPU checks

Run `git submodule update --init engine/llama.cpp` once, then `./scripts/check-cpu` with the pinned Rust toolchain, CMake 3.24 or newer, a C++17 compiler, cargo-deny and Bash. The suite builds the engine for the CPU and needs neither a GPU nor model weights.

## Security and limitations

- **Single active session**: `lexis-server` admits one dictation session at a time and rejects concurrent clients while busy.
- **Host-loopback publication, no auth/TLS**: Inside the container `lexis-server` listens on `0.0.0.0:8765` without authentication or TLS (while rejecting browser `Origin` headers), and [`docker/start.sh`](docker/start.sh) publishes on host loopback (port 8765 by default). Keep that loopback binding and use SSH on a trusted host.
- **Logical session isolation**: Dropped or cancelled sessions abort active work and discard queued audio, drafts, transcripts, and session dictionaries before the next session opens so subsequent requests never reuse them. Model state can persist in GPU memory until the container stops. Run a dedicated worker per trusted user.
- **External weights**: Cohere Transcribe 2 2B, LoRA checkpoints, Qwen3.5-4B GGUF weights, optional Wav2Vec2 CTC checkpoints, and private evaluation audio are not bundled in this repository.

## License

Lexis code and documentation are licensed under the [Apache License, Version 2.0](LICENSE) (matching `Cargo.toml`). External model weights and third-party datasets remain subject to their own licenses.
