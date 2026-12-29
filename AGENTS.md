# Lexis

Read [README.md](README.md) and the affected code, manifests and tests.
Use [rust-strict](.agents/skills/rust-strict/SKILL.md) for all Rust and Cargo
changes and reviews. Run `git submodule update --init .agents/skills/rust-strict`
if the checkout is missing. Keep its revision pinned.

Write code, comments, diagnostics, CLI help, file names and documentation in
English.

The Cargo workspace contains the Mac client, the WebSocket server, the
inference engine and the protocol constants and wire types they share. The server process
owns transcription, segmentation and optional correction.

Keep the code free of any particular language, model or machine:

- Language-specific text lives in a writing pack under `resources/languages/`.
- A model-specific rule lives in the engine, behind its model type.
- A tuned value lives in `server/src/config.rs` with its default, and a
  protocol limit in `protocol/`. Never repeat either as a literal.
- A machine name, path or personal vocabulary never enters Git.

Treat a dropped session as cancelled. Never reuse its text or vocabulary.
Keep recordings, credentials, personal dictionaries, weights and local machine
paths out of Git. Separate CPU tests from measured GPU timings.

After each experiment on the GPU host and its checks, close its temporary SSH
forwards. Remove only its temporary containers, unused image tags and
reproducible scratch copies. Never prune globally. Preserve active models,
user data and results. Verify that the Mac still reaches the intended live
worker, then delete the container and image of the release it replaced.

Check Rust with `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`,
`cargo test --locked --workspace` and `RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps`.
Run `./scripts/check-cpu` for the full gate, which enforces
`CARGO_BUILD_WARNINGS=deny` and also runs `lexis_bias_test` (Release and
ASan/UBSan), Cargo deny, `shellcheck`, and the isolated launcher checks. When
`LEXIS_NATIVE_DIR` is unset, it builds the engine for the CPU from the
`engine/llama.cpp` submodule; initialize it with `git submodule update --init
engine/llama.cpp`.

Behaviour tests compare with the JSON snapshots in `server/tests/golden/`.
After an intended change, rerun with `LEXIS_BLESS=1` and review the diff of
those files like code. See [server/tests/README.md](server/tests/README.md).
