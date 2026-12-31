# Dictate from a Mac

[Home](../README.md) · [Inference engine](../engine/README.md) · [Tests](../server/tests/README.md)

## Try dictation

These commands use the container created by
[`docker/start.sh`](#build-and-start-the-server) through the
[Mac launcher](#set-up-the-mac).

```bash
./scripts/lexis --mic --profile terminal --dictionary examples/terminal.txt
./scripts/lexis --mic --profile conversation --correction
./scripts/lexis --wav /path/to/dictation.wav --term Tailscale --term /doc --json
```

The first two commands use the Mac microphone through FFmpeg and AVFoundation.
The CLI checks that FFmpeg runs before connecting. It opens the microphone
only after the server accepts the session and confirms the requested settings.
A device failure at that point closes the session.

Wait for “Microphone active.” Speak, then press **Ctrl+C** to finish. The CLI
stops FFmpeg and sends complete samples already in the capture pipe, up to
64 KiB of unread audio and the 30-minute recording limit. Audio still inside
FFmpeg can be lost. The pending write and the entire drain share 500 ms.
If the pipe exceeds the byte limit, the drain times out or the recorder
exits unexpectedly, the CLI aborts the session.

A second **Ctrl+C**, `SIGTERM` or `SIGHUP` aborts immediately. The terminal
shows previews. Once the client validates the full transcript, it prints it
to standard output.

The third command replays a 16 kHz mono PCM16 WAV file in real time. Use a
seekable file and leave it unchanged until replay finishes. The CLI checks
the format, declared sizes and 30-minute limit before connecting, then reads
the audio in blocks from the same open file. It detects a premature end of
the audio, but an in-place rewrite of the same length can go undetected.
**Ctrl+C** during replay aborts immediately.

You can also open [Dictate with Lexis.command](../scripts/Dictate%20with%20Lexis.command) from Finder. It uses the `codex` profile and the small example dictionary and displays the transcript in the terminal. To select a microphone by index, add `--device 0` to a microphone command. To list devices, run `ffmpeg -f avfoundation -list_devices true -i ""`.

### Dictionaries and options

Use a UTF-8 dictionary file with one written form per line. Each `--term` adds one entry. You can switch dictionaries or use an empty list for the next session without reloading the model. Keep personal dictionaries in `.local/`. Even when the server accepts the list, the decoder may retry without it. The segment status then reads `retried_empty`.

Dictionary entries are spelling hints. The proofreader may change them, including words such as `high`. Lexis checks the spelling and order of numeric literals and slash commands in each proofread block. Numeric literals include attached signs and exponents, as in `−12,5` and `1e-3`. A hyphen in `tool-2` or `1-3` is a separator. The check also protects compound commands such as `/agent:explain` and version tags such as `v1.2.3-beta.1`. A space-delimited slash command inside a sentence allows early proofreading. A path or quoted command keeps the split provisional.

Replacement pairs rewrite recognized text. Pass a UTF-8 file with one `HEARD=WRITTEN` pair per line to `--replacements`, or add single pairs with `--replacement`. Lexis writes the written form wherever the recognizer produces the heard form as a whole word, ignoring case and extra spaces. The longest heard form wins. Each preview and committed segment is rewritten once before proofreading, so a heard form split by a segment cut stays unchanged. The proofreader does not receive the pairs. If it changes how often a written form appears, Lexis rejects that edit as a [protected value](#streaming-behavior). It may attach or add punctuation marks, but not remove one that a pair wrote. A pair fires on every match, including an ordinary phrase that reads the same, so keep heard forms specific.

Include the full spelling of each command, such as `/doc` or `/inspect`. Test both the command and an ordinary phrase to catch accidental slashes. For example, when the speaker asks someone to send the documentation, Lexis should leave out the slash.

| Option | Effect |
|---|---|
| `--profile codex` | Selects the default profile. The other profiles are `terminal` and `conversation`. The profile name fills the `{profile}` placeholder of the writing pack and selects the terms of a [profiles file](#streaming-behavior). |
| `--mode clean` | Selects the default transcription mode. Use `verbatim` to retain more features of spoken language. |
| `--correction` | Requests proofreading. The server must have a proofreader loaded. In clean mode, the server starts proofreading completed sentences during speech. |
| `--preview-ms 960` | Requests an update every 960 ms of audio. Without it the server uses its own [cadence](#tuning). Accepted values range from 20 to 65,535 ms. |
| `--preview-display defer-one` | Hides an unconfirmed trailing word in terminal previews until the next preview agrees or the segment commits, while showing a single-word preview immediately. The default is `replace`. JSON events and the final transcript stay unchanged. |
| `--json` | Prints one JSON event per line, including local timings. Events can contain dictated text. |

If a segment still cannot be decoded, the command fails. In text mode, the client withholds partial transcripts from standard output. When standard output is a TTY in text mode, the client also refuses to print transcripts containing control or Unicode bidirectional override characters. In JSON mode, events remain available for diagnosis. The client exits with code 1 for a session error and 2 for invalid command-line syntax.

## Use Bloop

[Bloop](https://github.com/robinber/bloop) is a macOS menu bar dictation app. **Use its Lexis test build only.** The example launchers use [the local `lexis-health` binary](#set-up-the-mac) to reject servers that do not report French. Rebuild the client after updating the checkout. The Bloop branch `feat/core-dictation` supports `BLOOP_CORE_PORT`. Older versions can ignore this variable and send audio to their usual provider.

On a configured Mac, quit Bloop from the menu bar and open [Bloop with Lexis.command](../examples/bloop/Bloop%20with%20Lexis.command). Check that the menu shows **Core** (the previous working name used by this Bloop branch). Hold **Right Command** to dictate. Bloop handles microphone capture and text insertion. The launcher refuses to start a second copy. To switch back, quit the test build and open the installed version of Bloop.

The test provider uses French, the `codex` profile, `clean` mode, and the written forms from the current Bloop dictionary. The default launcher disables proofreading. To request proofreading, use [Bloop with Lexis Proofreading.command](../examples/bloop/Bloop%20with%20Lexis%20Proofreading.command) with a compatible build. Check that the menu says **Core · French · Proofreading**. Both launchers bypass Mistral. A Lexis error interrupts dictation. The test build shares Bloop’s configuration files and macOS identity. Keep settings unchanged during a comparison.

On a new Mac, build the test branch in its own directory and sign the application bundle. From the Lexis repository root, point `.local/bloop-core` to the executable inside that bundle.

```bash
mkdir -p .local
ln -s /path/to/Bloop.app/Contents/MacOS/Bloop .local/bloop-core
ln -s /path/to/correction-enabled/Bloop.app/Contents/MacOS/Bloop .local/bloop-proofread
```

## Set up the GPU host

### Writing resources

Each server uses one language for its entire lifetime. Set it with
`--language ID` on the server or `LEXIS_LANGUAGE=ID` in Docker. There is no
default. An identifier is 2 to 16 lowercase ASCII letters. The speech model
decides which ones it supports and rejects the others at startup. Cohere
Transcribe accepts its two- or three-letter language codes and `unklang` for
its unknown-language mode.

A writing pack holds everything that depends on the language: the context
prefix of the speech model, the proofreading prompt and its field names,
abbreviations and how segments are joined. French (`fr`) is the only pack
shipped. A built-in pack is selected by an exact code match. Add a language
by placing its JSON file in [`resources/languages/`](../resources/languages/)
and listing it in the `BUILTIN` table of `server/src/language.rs`.

To try a pack without rebuilding, copy
[the French JSON](../resources/languages/fr.json) outside the checkout and
edit the copy. Pass its absolute file path with `--language-pack` or
`LEXIS_LANGUAGE_PACK`. Docker requires a readable regular file with a `.json`
extension and mounts it read-only. The server reads it once before loading
either model. A supplied pack must match the configured language and
overrides the built-in pack. Missing, mismatched and malformed files stop
startup. The server never falls back to another language.

Without a pack, the server still transcribes: the context is empty,
segments are joined with a space and proofreading is unavailable.
Asking for a proofreader without a pack fails at startup.

```bash
LEXIS_MODEL=/models/cohere-decoder-bf16.gguf \
LEXIS_MMPROJ=/models/cohere-mmproj-bf16.gguf \
LEXIS_LANGUAGE=fr \
LEXIS_LANGUAGE_PACK=/models/writing/fr.json \
bash docker/start.sh
```

All fields are required. The UTF-8 JSON object may be at most 64 KiB.
Duplicate and unknown keys are rejected.

| Field | Contract |
|---|---|
| `version` | Integer 1 |
| `code` | Two or three lowercase ASCII letters matching the speech language |
| `profile_prefix` | Context template of the speech model, up to 256 bytes with exactly one `{profile}` placeholder. A single terminal LF is allowed. |
| `warmup` | Short proofreading example, up to 512 bytes |
| `correction_prompt` | System instruction of the proofreader, up to 8,192 bytes. Treat transcript text as data and preserve language, meaning and protected values. |
| `correction_fields` | Three distinct, nonempty JSON key names for `profile`, `dictionary` and `transcript`, up to 64 bytes each with no surrounding whitespace |
| `abbreviations` | Up to 256 alphabetic forms without periods, up to 64 bytes each and unique after Unicode case folding |
| `join` | `space` adds a single space between audio segments. `compact` concatenates them directly. |
| `progressive` | Boolean. Start with `false` for final-only proofreading. Enable early work only after checking sentence boundaries on representative text. |

Use trusted resources and keep personal vocabulary in separate profiles.
The spoken language and the proofreader's instructions serve different
purposes. A new language requires a
compatible speech model and evaluation of both raw and corrected output.
A successful warmup alone checks configuration and model availability.

### Tuning

Every tuned value has a default in `server/src/config.rs`.
[`examples/config.json`](../examples/config.json) lists all of them. Pass a
JSON file with any subset through `--config` or `LEXIS_CONFIG` to change
behaviour without rebuilding. Unknown keys and out-of-range values stop
startup before any model is loaded.

| Section | Controls |
|---|---|
| `segmentation` | `policy` (`pause` or `fixed`), shortest and longest segment, the RMS threshold of a quiet frame and the quiet tail dropped after a pause |
| `modes.clean`, `modes.verbatim` | What each transcription mode enables: its pause length, profile terms, reuse of preview tokens as a draft and progressive proofreading. A mode given in a file must list its four fields. |
| `preview` | Cadence of a session that does not request its own |
| `speech` | Token budget of one segment decode, the startup warmup, and how the decoder uses the dictionary (see below) |
| `proofreading` | Expected model architecture, context window, draft reuse, the output allowance formula and the request, recovery and release limits |
| `timeouts` | Startup and each phase of a connection |

The speech and proofreading budgets, the longest segment and the startup
audio are checked against the limits of the loaded models at startup.
`proofreading.release_ms` must stay below `timeouts.drain_ms`, so the client
still receives the final text. `lexis-cli` waits 60 seconds for the result
after `finish`: keep `timeouts.drain_ms` below that when using it.

`proofreading.speculative` works on pure-attention architectures and on hybrid
or recurrent architectures whose llama.cpp backend supports recurrent-state
rollback (such as the default `qwen35`). Set it to `false` on recurrent or
hybrid architectures without that rollback support, otherwise the proofreader
fails to load.

```bash
printf '%s\n' '{"segmentation": {"max_ms": 12000}, "modes": {"verbatim": {"quiet_ms": 300, "profile_terms": true, "reuse_drafts": false, "progressive": false}}}' > /models/tuning.json
LEXIS_CONFIG=/models/tuning.json ... bash docker/start.sh
```

`speech.bias` favours the terms of the session dictionary while decoding,
through a prefix tree of their tokens. Keep the dictionary short: each extra
term is one more word that can replace a badly heard one.

| `speech.bias` field | Effect |
|---|---|
| `strength` | Scale of every bonus, in logits. `0` turns the bias off entirely, whatever the other two values. |
| `start_score` | Relative bonus of the first token of a term. A high value inserts terms nobody said. |
| `depth_scaling` | Relative bonus of each later token, which also earns the logarithm of its depth. |

A token that continues a term also earns back what leaving it would refund, up
to the bonus of the second token. Without that limit, the opening of a term
would write the rest: "Claude" alone would become "Claude Code".

### Health

A successful `/health` reports `ready`, `busy`, the speech `language`, a
`language_pack` object with `code`, `version` and `source` (`builtin` or
`external`), whether a `proofreader` is loaded, whether `progressive`
proofreading is available, `profile_count` and `load_ms`.
The pack field is null without a pack. Neither prompts, file paths nor
personal vocabulary are included.

### Build and start the server

The [Dockerfile](../docker/Dockerfile) builds the Rust server in release mode
with CUDA 13.0.1 and GPU architecture 121a-real. It pins the image digests,
Ubuntu build package snapshot, llama.cpp revision and Cargo lockfile.
The image carries only the three CUDA libraries the server links against.
The driver comes from the NVIDIA container runtime.

On the GPU host, use absolute, readable paths. The decoder, the matching
audio encoder and the language are required. The proofreading model,
profiles and tuning file are optional. With `LEXIS_PROOFREADER` set, expect
`"proofreader":true` in `/health`. The client still chooses `--correction` per dictation.

For a base Cohere checkpoint, use the converter in
[llama.cpp at the pinned revision](https://github.com/ggml-org/llama.cpp/tree/6790357d4f99d81e3ead72b4e7f64e33467d6066).
Run these offline preparation commands from its checkout with the converter's
Python dependencies installed. Set `CHECKPOINT` to the checkpoint directory
and `OUTPUT` to a new directory outside the repository.

```bash
mkdir "$OUTPUT"
python3 convert_hf_to_gguf.py "$CHECKPOINT" --outtype bf16 --outfile "$OUTPUT/cohere-decoder-bf16.gguf"
python3 convert_hf_to_gguf.py "$CHECKPOINT" --mmproj --outtype bf16 --outfile "$OUTPUT/cohere-mmproj-bf16.gguf"
```

Build the image from the Lexis checkout and adjust the example paths to the prepared files.

```bash
docker build --target native -t lexis:native -f docker/Dockerfile .
LEXIS_MODEL=/models/cohere-decoder-bf16.gguf \
LEXIS_MMPROJ=/models/cohere-mmproj-bf16.gguf \
LEXIS_LANGUAGE=fr \
LEXIS_PROOFREADER=/models/Qwen3.5-9B-Q4_K_M.gguf \
LEXIS_PROFILES="$PWD/examples/profiles.json" \
bash docker/start.sh
```

`LEXIS_MODEL`, `LEXIS_MMPROJ` and `LEXIS_LANGUAGE` are required. Use a
[matching writing pack](#writing-resources) or leave `LEXIS_PROOFREADER` unset
when none is available. The proofreader must have the architecture named in
[`proofreading.architecture`](#tuning). Keep personal profiles outside Git.
To select another local image, set `LEXIS_SERVICE_IMAGE`. Configure a
different build parallelism with `--build-arg BUILD_JOBS=6` or GPU
architecture with `--build-arg LLAMA_CUDA_ARCH=...`. Only architecture 121a-real
has been tested.

`docker/start.sh` names the container `lexis-server` and publishes
it on `127.0.0.1:8765`. Set `LEXIS_CONTAINER` and `LEXIS_PORT` to change them.
The root filesystem and model mounts are read-only, all Linux capabilities are
dropped, `no-new-privileges` and a 256-process limit are enforced, and a 64 MB
temporary filesystem is mounted at `/tmp`. Run as the unprivileged host user
who can read the files. The server owns the speech model and the optional proofreader in
one process. See [startup and queues](#run-the-server-without-docker) for
details.

On the Mac, use the SSH alias and build steps in [Mac setup](#set-up-the-mac).
Use these commands to manage this container.

```bash
./scripts/lexis start
./scripts/lexis status
./scripts/lexis --wav /path/to/dictation.wav --json --correction
./scripts/lexis stop
```

Omit `--correction` without a proofreader. Do not tag a trial image with the
name of the image in service.

## Streaming behavior

With the default [tuning](#tuning), a `clean` session:

- **commits on a 440 ms pause** (240 ms in `verbatim`). Release still closes the segment immediately, and the nine-second limit is the same in both modes.
- **verifies previews**, rechecking the previous draft against the latest audio before decoding from the first mismatch.
- **proofreads progressively** when a proofreader is loaded and `--correction` is enabled, starting edits on completed sentences while speech continues.

Export these optional settings on the GPU host before creating a container with `docker/start.sh`:

| Variable | Effect |
|---|---|
| `LEXIS_PROFILES=/absolute/path/to/profiles.json` | Mount optional spelling hints read-only. See the [example file](../examples/profiles.json). Use a dedicated server for a personal profile. All clients of that server share its configured hints. |
| `LEXIS_CONFIG=/absolute/path/to/config.json` | Mount a [tuning file](#tuning) read-only. |
| `LEXIS_TRACE_UNTIL` | Unix timestamp in seconds. Server metrics go to standard error while the deadline is in the next 24 hours. An absent, invalid or expired value disables them. Restarting a container keeps the same deadline. |

Queued audio takes priority over previews. Pause and duration cuts restart the preview interval at the cut. The first preview comes after `preview.first_ms` of audio (240 ms by default), once per dictation. Later previews follow every `preview.interval_ms` (480 ms by default) unless the client requests its own interval.

Quiet frames count toward the preview interval. A preview during a pause can confirm a sentence for early proofreading. If a segment ends when a preview is due, the commit takes priority. Release processes the complete segment, including any partial frame.

These intervals describe audio positions. Actual display times depend on transport and decoding. When the decoder takes longer than the interval, pending work can delay the final transcript and the completion of a cancellation request while an in-flight decode finishes. Avoid short intervals on a shared server.

An audio cut can occur in the middle of a sentence. ICU4X proposes sentence boundaries. Progressive proofreading checks both sides before scheduling an edit. The writing pack controls the separator between audio segments and whether early proofreading runs. A split within a segment preserves the exact separator from the committed text, including an empty separator. It keeps ambiguous endings such as abbreviations, dotted numbers and quoted text together. The edit stays provisional until the next committed segment confirms the break. If the continuation contradicts the preview, Lexis drops the edit and any dependent draft, then proofreads the combined text. Audio offsets and the raw transcript stay unchanged.

For languages that join segments with a space, a path, email address or dotted name in an earlier segment stops blocking a split once a later segment ends a sentence cleanly. The next preview must still show a safe break, and its commit must confirm it. Without a preview the segments stay together during speech. Quotation marks and backticks keep the pending block together. Languages that join segments without spaces retain the same caution for paths and addresses.

If the last confirmed block exceeds the proofreader's context window, progressive proofreading checks the sentence break closest to the byte midpoint of that block. If both sides pass the sentence checks, Lexis tries each part once under the original release deadline, preserving the exact separator. A missing or unsafe break or a second context overflow restores the full raw transcript. Earlier blocks and final-only proofreading never trigger this retry.

Lookahead gives committed text priority and runs one proofreading job at a time. If a different opening sentence passes the same two-preview check, Lexis can replace a finished attempt once per segment. At commit, the opening must match exactly, including punctuation, and the next sentence must still be visible. Otherwise Lexis discards the attempt and proofreads the full committed text as usual. When the committed text invalidates an active draft, Lexis asks the proofreader to stop that job at the next token boundary. It waits for the current model call to exit before starting another. The corrected block shares the original deadline. A GPU operation already in progress can still delay release. A timeout, unavailable backend or invalid output restores the full raw transcript. Cancellation discards the result.

When a preview ends a sentence, Lexis also corrects the block that a release at that moment would leave to proofread. If the committed text is identical, the final text uses that correction and only waits for what remains of it. Otherwise Lexis discards it and proofreads the committed text. `early_jobs` counts such a correction only when a later background job reuses it during speech.

Lexis compares the exact spelling and order of recognized numbers, versions and slash commands. This includes Arabic decimal and grouping separators and combining marks in commands. A command adjacent to ideographic text can still be protected. Ordinary prose outside the protected span remains editable. These checks do not repair a value misheard during speech recognition.

When the proofreader changes a protected value, Lexis keeps that confirmed block verbatim. It retains independent edits only if the original blocks reconstruct the raw transcript exactly and the assembled result passes the literal and replacement checks. A mixed result uses `ok` when it contains a valid edit. If the check fails or no edit survives the rejection, the client receives raw text with `protected_value`. The progressive `final` event and `end` trace count blocks kept verbatim for this reason in `protected_fallback_blocks`.

The progressive `final` event counts all background jobs in `early_jobs`. It reports speculative attempts in `prefix_attempts` and those used in the final correction in `prefix_reused`. The difference is `prefix_rejected`, which includes superseded attempts and all attempts on fallback.

For example, set `export LEXIS_TRACE_UNTIL=$(($(date +%s) + 3600))` for one hour. Inspect with `docker logs lexis-server 2>&1 | grep lexis_trace`, substituting your container name. Events contain segment offsets, boundary reason, decode duration, token and dictionary match counts and review flags. They omit audio, text, terms and client identifiers. A match counts a spelling present in the output. A new match since the previous preview can be correct or incorrect. A suspected broken join means a stop followed by lowercase text in the next segment. These signals need manual validation. Expiration stops collection. Docker keeps earlier records according to its log retention settings.

The top-level `decode_ms` and `verified_tokens` on a segment describe its final
recognizer call. The nested `recognition` object sums all `calls`, including
`preview_calls` that yielded no visible text. It counts `input_samples` each
time a growing audio prefix is submitted and totals `elapsed_ms` and
`verified_tokens` across those calls. One call can hit the cache or retry
without a dictionary. Use these totals to compare preview schedules. They do
not identify individual GPU operations. The `end` trace reports `cleanup_ms`
separately for the time spent stopping and joining the proofreading worker
before sending the final text.

Each `correction` trace describes one proofreading attempt. It records whether the call ran in the background (`early`), its elapsed time, an estimated input size, prompt and output counts, and the output budget. The `cause` field separates an answer that used its whole allowance (`output_budget`), one cut by the context window (`length`), the shared release deadline (`deadline`), insufficient context (`context_too_long`) and rejected edits to protected values or written replacement forms (`protected_value`). A superseded draft can still lead to a successful final result. The `end` trace reports the final `status` and counts successful empty-dictionary retries in `retries`.

In a mode that enables profile terms, a nonempty client dictionary can receive additional spellings from the selected profile. Lexis keeps the requested entries in order and appends missing forms case-insensitively. If adding the missing profile terms would exceed the 512-entry limit, Lexis leaves the caller's dictionary unchanged (`profile_terms_added: 0`). An empty dictionary stays empty. The `opened` response reports the original `dictionary_size` and a separate `profile_terms_added`. An empty-dictionary retry drops both lists. Leave profiles unset to compare with the dictionary alone.

## Set up the Mac

Use Rust 1.100, FFmpeg and an SSH alias for the GPU host that works without an interactive prompt. Run these commands from the Lexis repository root and replace `gpu-host` with that alias. The launcher validates the health response with the local `lexis-health` binary. It keeps the tunnel open and the models loaded between calls.

```bash
mkdir -p .local
printf '%s\n' gpu-host > .local/host
cargo build --release --locked -p lexis-cli -j 3
./scripts/lexis start
./scripts/lexis status
```

The launcher manages the `lexis-server` container on port 8765 by default. It checks that Docker publishes container port 8765 only on the selected loopback address and reserves the local port before starting a stopped container. A cold start can take more than a minute. If startup fails, the launcher closes any tunnel it just opened. Check the container on the GPU host if it started but failed the health check.

Run `./scripts/lexis stop` between dictations to free GPU resources. The launcher requires a matching tunnel and a ready, idle server. It stops the verified container by ID, then closes the tunnel. If the tunnel dropped while Lexis was running, reconnect with `./scripts/lexis start` first. The next session restarts a stopped container.

This builds both `lexis-cli` and the launcher’s local JSON validator, `lexis-health`. Repeat the release build command after updating the source. The standalone client `target/release/lexis-cli` also accepts `--url` for an existing server or tunnel.

To select another pre-created container after stopping the launcher, write its name and remote loopback port with `printf '%s\n' 'lexis-iteration 18768' > .local/service`. Run `./scripts/lexis start`. The Mac keeps local port 8765. To return to the default, stop the selected service, move `.local/service` aside and start again.

## Run the server without Docker

Configure the [CUDA build](../engine/README.md#build) on the GPU host first
and keep `LEXIS_NATIVE_DIR` exported. Without that variable Cargo links a CPU
build of the engine. Set `LEXIS_MODEL_DIR` to the directory containing the
converted GGUFs and `LEXIS_PROOFREADER` to the chat GGUF file. Choose an
unused loopback port on the trusted host.

```bash
cargo build --locked -p lexis-server
target/debug/lexis-server --listen 127.0.0.1:8766 --language fr \
    --model "$LEXIS_MODEL_DIR/cohere-decoder-bf16.gguf" \
    --mmproj "$LEXIS_MODEL_DIR/cohere-mmproj-bf16.gguf" \
    --proofreader "$LEXIS_PROOFREADER" --profiles examples/profiles.json
```

`--model`, `--mmproj` and `--language` are required. Omitting `--proofreader` disables proofreading and
a request for correction fails at open. Add `--config FILE` to change the
[tuning](#tuning) and `--language-pack FILE` to replace the
[writing pack](#writing-resources). On the Mac, forward the separate port
using the trusted SSH alias. Keep the SSH command running while testing and
close it with Ctrl+C afterward.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:127.0.0.1:8766 gpu-host
```

In another terminal, wait for `ready=true` and `busy=false`.

```bash
curl -fsS http://127.0.0.1:8766/health
target/release/lexis-cli --url ws://127.0.0.1:8766/v1/dictation \
    --wav "$SAMPLE_WAV" --correction --json
```

One owner thread loads and warms the models off the HTTP runtime. If startup
exceeds `timeouts.startup_ms`, the server requests cancellation, closes the
HTTP listener and gives the loader up to five more seconds to stop. The
executable then exits with an error even if a model call is still blocked.

The health endpoint reports configured capabilities. The
`opened.correction_ready` field indicates availability for the current session,
including recovery.

The server forwards PCM directly to the resident session. A bounded input
queue holds 90,000 audio messages, 30 minutes of 20 ms packets, and reserves
one slot for `finish`. A client can send a recording faster than it was
spoken. The server skips previews while it catches up, and
`timeouts.drain_ms` still limits the wait after `finish`. Output is bounded
to 32 events. Overflow cancels the session. A blocked socket write
is limited by `timeouts.write_ms`. The WebSocket transport drives the stream
processor through `DictationSession` without a separate capture thread.

## WebSocket protocol

Each connection to `ws://127.0.0.1:8765/v1/dictation` carries one dictation session. The server rejects a second client while busy. Up to 8 concurrent connections while loading or busy receive a JSON `error` event; excess concurrent attempts or requests during shutdown receive HTTP `503`. Both `/health` and `/v1/dictation` require a loopback `Host` header (`localhost`, `127.0.0.1`, or `[::1]`), and the server rejects requests with a browser `Origin` header.

1. Open a session with a JSON text message like the example below.
2. Wait for `opened` and check its session ID. Send binary messages containing 16 kHz mono PCM16 little-endian samples. A 20 ms packet contains 640 bytes. Each message must have an even length between 2 and 32,768 bytes.
3. Replace the active draft on each `preview`. Append each `commit` exactly once. A `quiet_tail` commit counts up to 100 ms of residual silence after a pause and contains no text. Record any `review` event.
4. Send `{"op":"finish"}`. The server may send additional commits before `raw`, `final`, and `end`. Before inserting text, confirm that no `review` occurred, `raw.needs_review` is false, the session ID matches, and `end.end` equals the sample count sent. `end.status` must be `"normal"`. An `error` or premature disconnect invalidates the session.

```json
{"op":"open","id":"demo","profile":"terminal","mode":"clean","correction":false,"dictionary":["/doc","Tokio","Tokyo"],"first_preview_ms":240,"preview_ms":480}
```

Only `op` and `id` are required. The server fills a missing profile, mode or
preview interval with its defaults. The limits of this protocol are the
constants of the [`lexis-protocol`](../protocol/src/lib.rs) crate.

Each server event must fit within `MAX_SERVER_EVENT_BYTES` (1 MiB), including
all fields and JSON escaping. If an event would exceed that limit, the server
discards it, stops the session and sends an `error` if the connection still
allows it. Discard any text already received for that session.

### Proofreading time budget and cancellation

Once final speech recognition finishes and the server emits `raw`, the proofreading release budget starts (`proofreading.release_ms`, 15 seconds by default), so a slow final decode does not consume it. Both final and progressive proofreading share this deadline. If the proofreader runs out of time, Lexis discards all edits and returns the complete raw transcript with status `incomplete`. The `correction_ms` field counts only the wait after `raw`.

To cancel during capture, send `{"op":"cancel"}`. The server signals any background generation to stop and waits for it to exit. The server replies with `end` and status `cancelled`, without `raw` or `final`. Closing the connection during capture also cancels the session. Discard its drafts and commits.

After `finish`, keep the WebSocket open until `end` to use the result. If the connection drops during proofreading, the server stops generation and finishes cleanup before admitting another client. The server also accepts an explicit `cancel` after `finish` while work
is pending. It discards queued results and waits for cleanup before sending
`end` with status `cancelled`. Ignore any text already received for an
abandoned session.

The proofreader checks the deadline and cancellation between tokens. A running GPU operation or speech recognition step can take longer. The server allows `timeouts.drain_ms` (45 seconds by default) after `finish` to drain speech recognition and proofreading cleanup. Treat a timeout or a missing `end` as a failed session. The server keeps the slot reserved until cleanup completes, including after a timeout. It continues serving health checks while waiting.

### Proofreading results

The `final.status` field describes proofreading. The transcript stays in the language of the recording.

| Status | Meaning |
|---|---|
| `disabled` | Proofreading was off. The final text matches the raw transcript. |
| `ok` | The proofreader returned a complete result that passed the checks. |
| `silence` | There was no text to proofread. |
| `needs_review` | A segment could not be decoded. Do not insert this result. |
| `incomplete` | Proofreading ran out of time or stopped before completing the output. Lexis kept the raw transcript. |
| `unavailable`, `context_too_long`, `invalid`, `protected_value` | Lexis kept the raw transcript because proofreading failed, exceeded the context limit, or changed a protected value or a written replacement form. |

The opening message may contain up to 64 KiB, with up to 512 dictionary entries of 256 UTF-8 bytes each. Dictionary terms feed the speech decoder's term-bias trie rather than its prompt context; with proofreading enabled, a large dictionary still counts against `proofreading.context_tokens`.

The optional `replacements` array holds up to 512 objects such as `{"heard":"Zorka","written":"Zorca"}`, with up to 256 UTF-8 bytes per form. A heard form needs a letter or digit and must be unique once case and spacing are ignored. With at least one pair, `opened.replacement_count` returns the number accepted. Servers older than this field reject it, so the CLI omits it when no pair is given.

The server stops a session if a rewritten segment or the joined raw text
alone exceeds `MAX_SERVER_EVENT_BYTES`. Previews replace one another and
do not accumulate against the raw text limit. Leave room for JSON fields
and escaping when expanding short expressions into long written forms.

After `opened`, the server cancels capture if it receives no valid audio for `timeouts.idle_ms` (20 seconds by default). Each accepted PCM packet resets the timer, including recorded silence. WebSocket pings, pongs and previews leave the timer unchanged. The server also rejects audio beyond 30 minutes. This transport limit says nothing about accuracy on long recordings.
