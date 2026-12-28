//! Synchronous, single-owner inference. A resident model may outlive many
//! requests. Only an explicit ASR session can reuse encoder state.
//!
//! Unsafe code is confined to the private C ABI module. Deterministic doubles
//! are restricted to unit tests and explicit `test-support` builds.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn, raw_borrows_via_references)]
#![deny(
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]

mod asr;
mod control;
mod proofread;

#[allow(
    unsafe_code,
    reason = "The native engine C ABI is confined to this private module"
)]
mod ffi;

#[cfg(any(test, feature = "test-support"))]
pub use asr::MockAsr;
pub use asr::{
    AsrEngine, AsrLimits, AsrModel, AsrOutput, AsrRequest, AsrSession, Cohere, Mode, TermBias,
    is_language_identifier,
};
pub use control::{Control, EngineError};
#[cfg(any(test, feature = "test-support"))]
pub use proofread::MockProofreader;
pub use proofread::{
    ChatModel, ChatOptions, ProofreadEngine, ProofreadLimits, ProofreadOutput, ProofreadRequest,
};
