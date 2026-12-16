//! Single-session WebSocket server and dictation business logic for Lexis.

pub mod diagnostics;
pub mod language;
pub mod literals;
#[cfg(any(test, feature = "native-gpu"))]
pub mod native_asr;
#[cfg(any(test, feature = "native-gpu"))]
pub mod native_proofread;
pub mod progressive;
pub mod prompts;
pub mod streaming;

#[cfg(any(test, feature = "native-gpu"))]
mod native;
#[cfg(feature = "native-gpu")]
pub use native::{NativeConfig, serve_native, serve_native_with_pack};

#[cfg(any(test, feature = "native-gpu"))]
mod protocol;
#[cfg(any(test, feature = "native-gpu"))]
use protocol::{Client, configure, reject, router};
