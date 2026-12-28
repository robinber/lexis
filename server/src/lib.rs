//! Single-session WebSocket server and dictation logic for Lexis.

pub mod config;
pub mod diagnostics;
pub mod language;
pub mod literals;
pub mod progressive;
pub mod prompts;
pub mod proofread;
pub mod replacements;
pub mod speech;
pub mod streaming;
pub mod text;

mod input;
mod protocol;
mod service;

pub use service::{ServerConfig, serve};
