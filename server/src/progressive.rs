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

/// Outcome status reported for proofreading and final session events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionStatus {
    /// Proofreading succeeded and preserved all protected literals.
    Ok,
    /// Proofreading was disabled for this session.
    Disabled,
    /// Session produced no spoken text.
    Silence,
    /// An unresolved ASR segment blocked proofreading.
    NeedsReview,
    /// Proofreading stopped early (cancelled, superseded, deadline, or non-stop finish).
    Incomplete,
    /// Proofreading returned empty output, `U+FFFD`, or mismatched assembled sources.
    Invalid,
    /// Input exceeded the proofreading model context window.
    ContextTooLong,
    /// Proofreading altered a protected number, version, slash command, or
    /// the written form of a session replacement.
    ProtectedValue,
    /// Proofreading backend was unavailable or failed.
    Unavailable,
}

impl CorrectionStatus {
    /// Return the canonical snake_case wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Disabled => "disabled",
            Self::Silence => "silence",
            Self::NeedsReview => "needs_review",
            Self::Incomplete => "incomplete",
            Self::Invalid => "invalid",
            Self::ContextTooLong => "context_too_long",
            Self::ProtectedValue => "protected_value",
            Self::Unavailable => "unavailable",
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
