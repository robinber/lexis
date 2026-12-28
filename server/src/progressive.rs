//! Dictation sessions, progressive sentence proofreading and the shared
//! deadline that follows the raw transcript.

mod proofreader;
mod session;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
mod window;

use serde::{Deserialize, Serialize};

use crate::literals::preserves_literals;

pub use lexis_protocol::CorrectionStatus;
pub use proofreader::{ProofreadCounters, Proofreader};
pub use session::{DictationSession, SessionConfig, SessionError, SessionEvent, SessionResources};
pub(crate) use window::CancelGate;
pub use window::{
    Clock, CorrectionContext, CorrectionWindow, GenerationStats, ProofreadBackend, ProofreadError,
    SystemClock,
};

/// Reason a proofreading call was halted cooperatively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The session was cancelled or disconnected.
    Cancelled,
    /// A speculative draft or provisional crossing was superseded.
    Superseded,
    /// The release deadline that follows the raw transcript expired.
    Deadline,
}

impl StopReason {
    /// Return the trace/wire string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Superseded => "superseded",
            Self::Deadline => "deadline",
        }
    }
}

/// Strip surrounding whitespace and control characters, which carry no text.
pub(crate) fn visible(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_whitespace() || ch.is_control())
}

fn validate_completed_text(raw: &str, raw_output: &str) -> (String, CorrectionStatus) {
    let trimmed = visible(raw_output);
    if trimmed.is_empty()
        || trimmed.contains('\u{fffd}')
        || trimmed
            .chars()
            .any(|ch| ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
    {
        return (raw.to_owned(), CorrectionStatus::Invalid);
    }
    let raw_chars = raw.trim().chars().count();
    let out_chars = trimmed.chars().count();
    if raw_chars >= 20
        && (out_chars.saturating_mul(2) < raw_chars
            || out_chars > raw_chars.saturating_mul(2).saturating_add(40))
    {
        return (raw.to_owned(), CorrectionStatus::Invalid);
    }
    if !preserves_literals(raw, trimmed) {
        return (raw.to_owned(), CorrectionStatus::ProtectedValue);
    }
    (trimmed.to_owned(), CorrectionStatus::Ok)
}

/// Validate one proofreading answer against `raw`.
///
/// An answer the model did not finish is never used. A finished one must be
/// visible text that keeps every protected literal of `raw`.
#[must_use]
pub fn validate_correction_output(
    raw: &str,
    output: &str,
    finished: bool,
) -> (String, CorrectionStatus) {
    if finished {
        validate_completed_text(raw, output)
    } else {
        (raw.to_owned(), CorrectionStatus::Incomplete)
    }
}
