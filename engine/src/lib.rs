//! Synchronous, single-owner inference. A resident model may outlive many
//! requests. Only an explicit ASR session can reuse encoder state.
//!
//! The default build contains only safe interfaces. Native engines and their
//! private C ABI require `native-gpu`. Deterministic doubles are restricted to
//! unit tests and explicit `test-support` builds.

#![cfg_attr(not(feature = "native-gpu"), forbid(unsafe_code))]
#![cfg_attr(feature = "native-gpu", deny(unsafe_code))]
#![deny(unsafe_op_in_unsafe_fn, raw_borrows_via_references)]
#![deny(
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]

mod asr;
mod control;
mod proofread;

#[cfg(feature = "native-gpu")]
#[allow(
    unsafe_code,
    reason = "The native engine C ABI is confined to this private module"
)]
mod ffi;

#[cfg(any(test, feature = "test-support"))]
pub use asr::MockAsr;
pub use asr::{AsrEngine, AsrOutput, AsrRequest, AsrSession, Mode};
pub use control::{Control, EngineError};

#[cfg(feature = "native-gpu")]
pub use asr::Cohere;
#[cfg(any(test, feature = "test-support"))]
pub use proofread::MockProofreader;
#[cfg(feature = "native-gpu")]
pub use proofread::Qwen;
pub use proofread::{ProofreadEngine, ProofreadOutput, ProofreadRequest};
