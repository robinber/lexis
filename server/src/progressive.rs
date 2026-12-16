//! Progressive sentence proofreading, shared post-`raw` deadlines, and dictation
//! session orchestration.

mod proofreader;
mod session;
#[cfg(test)]
mod tests;
mod window;

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{
    language::{self, segment},
    literals::{preserves_literals, py_strip},
};

pub use proofreader::{ProofreadCounters, Proofreader};
#[cfg(any(test, feature = "native-gpu"))]
pub(crate) use session::SessionResources;
pub use session::{DictationSession, SessionConfig, SessionError, SessionEvent};
#[cfg(any(test, feature = "native-gpu"))]
pub(crate) use window::CancelGate;
pub use window::{
    Clock, CorrectionContext, CorrectionWindow, GenerationStats, ProofreadBackend, ProofreadError,
    SystemClock,
};

/// Post-`raw` correction budget inside the server's 45-second drain timeout.
pub const RELEASE_DURATION: Duration = Duration::from_secs(15);

/// Check sentence completeness with the default writing resources.
#[must_use]
pub fn complete(text: &str) -> bool {
    language::french().is_ok_and(|pack| segment::complete(pack, text))
}

/// Check whether adjacent segments can safely be proofread independently.
#[must_use]
pub fn boundary(left: &str, right: &str, committed: bool) -> bool {
    language::french().is_ok_and(|pack| segment::boundary(pack, left, right, committed))
}

/// Find the first stable sentence using the default writing resources.
#[must_use]
pub fn sentence_prefix(text: &str) -> Option<&str> {
    segment::split(language::french().ok()?, text).map(|split| split.prefix)
}

// Qwen token budget and output validation
// ---------------------------------------------------------------------------

/// Estimate input token count for Qwen proofreading (`max(1, (chars + 2) / 3)`).
#[must_use]
pub fn estimated_input_tokens(raw: &str) -> usize {
    raw.chars()
        .count()
        .saturating_add(2)
        .saturating_div(3)
        .max(1)
}

/// Compute the Qwen output token budget (`min(1024, max(64, estimated * 2 + 32))`).
#[must_use]
pub fn proofread_token_budget(raw: &str) -> usize {
    let estimated = estimated_input_tokens(raw);
    estimated
        .saturating_mul(2)
        .saturating_add(32)
        .clamp(64, 1024)
}

/// Reason a proofreading call was halted cooperatively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The session was cancelled or disconnected.
    Cancelled,
    /// A speculative draft or provisional crossing was superseded.
    Superseded,
    /// The shared 15-second post-`raw` release deadline expired.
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
    /// Proofreading altered a protected number, version, or slash command.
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

fn validate_completed_text(raw: &str, raw_output: &str) -> (String, CorrectionStatus) {
    let trimmed = py_strip(raw_output);
    if trimmed.is_empty() || trimmed.contains('\u{fffd}') {
        return (raw.to_owned(), CorrectionStatus::Invalid);
    }
    if !preserves_literals(raw, trimmed) {
        return (raw.to_owned(), CorrectionStatus::ProtectedValue);
    }
    (trimmed.to_owned(), CorrectionStatus::Ok)
}

/// Validate one completed proofreading model response against `raw`.
///
/// Returns `(text, status, length_stop)`.
#[must_use]
pub fn validate_correction_output(
    raw: &str,
    raw_output: &str,
    finish_reason: Option<&str>,
) -> (String, CorrectionStatus, bool) {
    if finish_reason == Some("length") {
        return (raw.to_owned(), CorrectionStatus::Incomplete, true);
    }
    if finish_reason != Some("stop") {
        return (raw.to_owned(), CorrectionStatus::Incomplete, false);
    }
    let (text, status) = validate_completed_text(raw, raw_output);
    (text, status, false)
}
