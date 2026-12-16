//! Behaviour of the dictation logic on deterministic inputs.
//!
//! Tables of expected results live in `tests/golden/`. After an intended
//! change, rerun with `LEXIS_BLESS=1` and review the diff of those files.
#![cfg(test)]

#[path = "../support/golden.rs"]
mod golden;
mod support;

mod diagnostics;
mod literals;
mod progressive;
mod prompts;
mod sessions;
mod streaming;
