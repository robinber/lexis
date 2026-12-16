//! Single-session WebSocket server and dictation business logic for Lexis.

pub mod diagnostics;
pub mod language;
pub mod literals;
pub mod native_asr;
pub mod native_proofread;
pub mod progressive;
pub mod prompts;
pub mod streaming;

mod native;
pub use native::{NativeConfig, serve_native, serve_native_with_pack};

mod protocol;
use protocol::{Client, configure, reject, router};
