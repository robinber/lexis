# Lexis

Read [README.md](README.md) and the affected code, manifests and tests.
Use [rust-strict](.agents/skills/rust-strict/SKILL.md) for all Rust and Cargo
changes and reviews. Run `git submodule update --init .agents/skills/rust-strict`
if the checkout is missing. Keep its revision pinned.

Write code, comments, diagnostics, CLI help, file names and documentation in
English. Keep language-specific model inputs and speech samples in resource
files. Preserve the recorded reference fixtures.

The Cargo workspace contains the Mac client, native engine, WebSocket server and search scorer.
The GPU process owns transcription, segmentation and optional correction.
Treat a dropped session as cancelled. Never reuse its text or vocabulary.
Keep recordings, credentials, personal dictionaries, weights and local machine
paths out of Git. Separate CPU tests from measured GPU and product timings.

After each Spark experiment and its checks, close its temporary SSH forwards.
Remove only its temporary containers, unused image tags and reproducible
scratch copies. Never prune globally. Preserve active models, user data,
results and one known-good rollback image. Verify that the Mac still reaches
the intended live worker.

Check Rust with `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`,
`cargo test --locked --workspace` and `RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps`.
Run `./scripts/check-cpu` for the full gate, including Cargo deny and the
isolated launcher checks. It builds the engine for the CPU from the
`engine/llama.cpp` submodule; initialize it with `git submodule update --init
engine/llama.cpp`. The frozen experiments, reference worker and training
package have their own private repositories.
