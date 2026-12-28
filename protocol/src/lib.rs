//! Wire contract shared by the Lexis server and its clients.
//!
//! A client opens `ws://HOST:PORT/v1/dictation`, sends one JSON `open`
//! request, then little-endian mono PCM16 audio in binary messages, and
//! finally a JSON `finish` or `cancel`.

use std::{error::Error, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// TCP port the server listens on unless told otherwise.
pub const DEFAULT_PORT: u16 = 8765;
/// HTTP path of the dictation WebSocket.
pub const DICTATION_PATH: &str = "/v1/dictation";
/// HTTP path of the readiness report.
pub const HEALTH_PATH: &str = "/health";

/// Audio sample rate in Hz.
pub const SAMPLE_RATE: usize = 16_000;
/// Bytes of one 20 ms PCM16 frame.
pub const FRAME_BYTES: usize = 2 * (SAMPLE_RATE / 50);
/// Longest dictation, in samples (30 minutes).
pub const MAX_AUDIO_SAMPLES: usize = 30 * 60 * SAMPLE_RATE;
/// Largest binary message, in bytes of whole PCM16 samples.
pub const MAX_AUDIO_MESSAGE_BYTES: usize = 32 * 1024;
/// Largest text message, which bounds the `open` request.
pub const MAX_TEXT_MESSAGE_BYTES: usize = 64 * 1024;
/// Largest `/health` response payload accepted by health checks.
pub const MAX_HEALTH_BYTES: usize = MAX_TEXT_MESSAGE_BYTES;
/// Largest server-to-client WebSocket event message, in bytes.
pub const MAX_SERVER_EVENT_BYTES: usize = 1024 * 1024;
/// Duration of one PCM16 sample at [`SAMPLE_RATE`], in nanoseconds.
pub const NS_PER_SAMPLE: u64 = 1_000_000_000 / SAMPLE_RATE as u64;
/// Longest dictation duration, in whole minutes.
pub const MAX_AUDIO_MINUTES: u64 = MAX_AUDIO_SAMPLES as u64 / SAMPLE_RATE as u64 / 60;

// A frame fits in one audio message, which holds whole samples and stays
// below the transport's message limit.
const _: () = assert!(
    FRAME_BYTES <= MAX_AUDIO_MESSAGE_BYTES
        && MAX_AUDIO_MESSAGE_BYTES.is_multiple_of(2)
        && MAX_AUDIO_MESSAGE_BYTES <= MAX_TEXT_MESSAGE_BYTES
        && 1_000_000_000_usize.is_multiple_of(SAMPLE_RATE)
        && NS_PER_SAMPLE == 62_500
        && MAX_AUDIO_MINUTES == 30
);

/// Longest session identifier, in UTF-8 bytes.
pub const MAX_ID_BYTES: usize = 128;
/// Most terms in a session dictionary.
pub const MAX_DICTIONARY_TERMS: usize = 512;
/// Longest dictionary term, in UTF-8 bytes.
pub const MAX_TERM_BYTES: usize = 256;
/// Most replacement pairs in a session. Each form of a pair is bounded like
/// a dictionary term.
pub const MAX_REPLACEMENTS: usize = 512;
/// Shortest preview interval a session may request, in milliseconds.
pub const MIN_PREVIEW_MS: u32 = 20;

/// Whether `id` can identify a session: non-blank UTF-8 of at most
/// [`MAX_ID_BYTES`] bytes without control characters.
#[must_use]
pub fn is_valid_id(id: &str) -> bool {
    !id.trim().is_empty() && id.len() <= MAX_ID_BYTES && !id.contains(char::is_control)
}

/// Whether `term` can enter a dictionary: visible text of at most
/// [`MAX_TERM_BYTES`] bytes without control characters.
#[must_use]
pub fn is_valid_term(term: &str) -> bool {
    !term.trim().is_empty() && term.len() <= MAX_TERM_BYTES && !term.contains(char::is_control)
}

/// Whether `terms` can be a session dictionary: at most
/// [`MAX_DICTIONARY_TERMS`] valid terms.
#[must_use]
pub fn is_valid_dictionary<T: AsRef<str>>(terms: &[T]) -> bool {
    terms.len() <= MAX_DICTIONARY_TERMS && terms.iter().all(|term| is_valid_term(term.as_ref()))
}

/// A name that is not one of the accepted identifiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownName(pub String);

impl fmt::Display for UnknownName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown name: {:?}", self.0)
    }
}

impl Error for UnknownName {}

/// Writing profiles a session can request.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum WritingProfile {
    /// General prose and conversational dictation.
    Conversation,
    /// Shell commands and terminal workflows.
    Terminal,
    /// Code-oriented and agentic dictation.
    #[default]
    Codex,
}

impl WritingProfile {
    /// Every profile identifier, in declaration order.
    pub const NAMES: [&'static str; 3] = ["conversation", "terminal", "codex"];

    /// Return the canonical lowercase profile identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conversation => "conversation",
            Self::Terminal => "terminal",
            Self::Codex => "codex",
        }
    }
}

impl fmt::Display for WritingProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WritingProfile {
    type Err = UnknownName;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "conversation" => Ok(Self::Conversation),
            "terminal" => Ok(Self::Terminal),
            "codex" => Ok(Self::Codex),
            other => Err(UnknownName(other.to_owned())),
        }
    }
}

/// Transcription styles a session can request.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum TranscriptionMode {
    /// Punctuated and cleaned transcription.
    #[default]
    Clean,
    /// Unedited verbatim transcription.
    Verbatim,
}

impl TranscriptionMode {
    /// Every mode identifier, in declaration order.
    pub const NAMES: [&'static str; 2] = ["clean", "verbatim"];

    /// Return the canonical lowercase mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Verbatim => "verbatim",
        }
    }
}

impl fmt::Display for TranscriptionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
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
    /// Return the canonical `snake_case` wire string.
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

    /// Parse a canonical `snake_case` wire status string.
    #[must_use]
    pub fn parse_wire(raw: &str) -> Option<Self> {
        match raw {
            "ok" => Some(Self::Ok),
            "disabled" => Some(Self::Disabled),
            "silence" => Some(Self::Silence),
            "needs_review" => Some(Self::NeedsReview),
            "incomplete" => Some(Self::Incomplete),
            "invalid" => Some(Self::Invalid),
            "context_too_long" => Some(Self::ContextTooLong),
            "protected_value" => Some(Self::ProtectedValue),
            "unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }
}

/// One client-supplied replacement pair on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplacementPair {
    /// Text the recognizer writes.
    pub heard: String,
    /// Text the speaker wants in its place.
    pub written: String,
}

/// Origin of the active language pack reported by `/health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PackSource {
    /// Embedded language pack built into the server binary.
    Builtin,
    /// External language pack loaded from disk.
    External,
}

/// Metadata describing the language pack loaded by the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguagePackInfo {
    /// Language code of the pack.
    pub code: String,
    /// Pack schema version.
    pub version: u8,
    /// Whether the pack is built-in or external.
    pub source: PackSource,
}

/// Ready `/health` response payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Whether the server has finished loading models and accepts sessions.
    pub ready: bool,
    /// Whether a dictation session currently holds the exclusive slot.
    pub busy: bool,
    /// Active language identifier.
    pub language: String,
    /// Loaded language pack metadata, when one is configured.
    pub language_pack: Option<LanguagePackInfo>,
    /// Whether a proofreader model is loaded.
    pub proofreader: bool,
    /// Whether progressive proofreading is active for at least one mode.
    pub progressive: bool,
    /// Number of loaded writing profiles.
    pub profile_count: usize,
    /// Model load duration in milliseconds.
    pub load_ms: u64,
}

/// Operation tag for [`OpenRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenOp {
    /// Open a dictation session.
    #[default]
    Open,
}

/// Client `open` request sent as the first WebSocket text message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenRequest {
    /// Operation tag (`"open"`).
    pub op: OpenOp,
    /// Client-assigned session identifier.
    pub id: String,
    /// Writing profile for this session.
    #[serde(default)]
    pub profile: WritingProfile,
    /// Transcription mode for this session.
    #[serde(default)]
    pub mode: TranscriptionMode,
    /// Whether proofreading is requested.
    #[serde(default)]
    pub correction: bool,
    /// Session dictionary terms.
    #[serde(default)]
    pub dictionary: Vec<String>,
    /// Session replacement pairs; omitted when empty for backward compatibility.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replacements: Vec<ReplacementPair>,
    /// Optional delay before the first preview, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_preview_ms: Option<u16>,
    /// Optional recurring preview interval, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_ms: Option<u16>,
}

/// Server-to-client WebSocket event payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ServerEvent {
    /// Session opened and decoder initialized.
    Opened {
        /// Session identifier.
        id: String,
        /// Count of caller-supplied dictionary terms.
        dictionary_size: usize,
        /// Count of profile terms added to the session dictionary.
        profile_terms_added: usize,
        /// Count of replacement pairs; omitted when zero.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replacement_count: Option<usize>,
        /// Active transcription mode.
        mode: TranscriptionMode,
        /// Whether proofreading was requested.
        correction: bool,
        /// Whether proofreading is ready for this session.
        correction_ready: bool,
    },
    /// Active uncommitted segment draft.
    Preview {
        /// Session identifier.
        id: String,
        /// Inclusive start offset in samples.
        start: usize,
        /// Exclusive end offset in samples.
        end: usize,
        /// Preview text.
        text: String,
        /// Boundary reason (empty for previews).
        reason: String,
        /// Segment status identifier.
        status: String,
    },
    /// Finalized segment appended to the transcript.
    Commit {
        /// Session identifier.
        id: String,
        /// Inclusive start offset in samples.
        start: usize,
        /// Exclusive end offset in samples.
        end: usize,
        /// Committed segment text.
        text: String,
        /// Boundary reason identifier.
        reason: String,
        /// Segment status identifier.
        status: String,
    },
    /// Segment whose final decode stayed unresolved and needs review.
    Review {
        /// Session identifier.
        id: String,
        /// Inclusive start offset in samples.
        start: usize,
        /// Exclusive end offset in samples.
        end: usize,
        /// Segment text (typically empty).
        text: String,
        /// Boundary reason identifier.
        reason: String,
        /// Segment status identifier.
        status: String,
    },
    /// Assembled raw transcript emitted before proofreading finishes.
    Raw {
        /// Session identifier.
        id: String,
        /// Assembled raw text.
        text: String,
        /// Whether any segment required review.
        needs_review: bool,
    },
    /// Final transcript after optional proofreading.
    Final {
        /// Session identifier.
        id: String,
        /// Final transcript text.
        text: String,
        /// Proofreading outcome status.
        status: CorrectionStatus,
        /// Post-`raw` correction elapsed time in milliseconds.
        correction_ms: f64,
        /// Count of early background proofreading jobs submitted.
        early_jobs: usize,
        /// Progressive prefix attempts, omitted when progressive proofreading did not run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix_attempts: Option<usize>,
        /// Progressive prefix reuses, omitted when progressive proofreading did not run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix_reused: Option<usize>,
        /// Progressive prefix rejections, omitted when progressive proofreading did not run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix_rejected: Option<usize>,
        /// Protected-literal fallback blocks, omitted when progressive proofreading did not run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        protected_fallback_blocks: Option<usize>,
    },
    /// Normal or cancelled session termination event.
    End {
        /// Session identifier.
        id: String,
        /// Inclusive start offset in samples, omitted on cancelled ends.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<usize>,
        /// Exclusive end offset in samples, omitted on cancelled ends.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end: Option<usize>,
        /// Empty string on normal ends, omitted on cancelled ends.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        /// Empty string on normal ends, omitted on cancelled ends.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        /// End status (`"normal"` or `"cancelled"`).
        status: String,
    },
    /// Session or transport error event.
    Error {
        /// Associated session identifier, or `None` (`null` on wire) before a session opens.
        id: Option<String>,
        /// Redacted error message.
        message: String,
    },
}

impl ServerEvent {
    /// Return the wire `kind` tag of this event.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Opened { .. } => "opened",
            Self::Preview { .. } => "preview",
            Self::Commit { .. } => "commit",
            Self::Review { .. } => "review",
            Self::Raw { .. } => "raw",
            Self::Final { .. } => "final",
            Self::End { .. } => "end",
            Self::Error { .. } => "error",
        }
    }

    /// Return the session identifier attached to this event, if any.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        match self {
            Self::Opened { id, .. }
            | Self::Preview { id, .. }
            | Self::Commit { id, .. }
            | Self::Review { id, .. }
            | Self::Raw { id, .. }
            | Self::Final { id, .. }
            | Self::End { id, .. } => Some(id.as_str()),
            Self::Error { id, .. } => id.as_deref(),
        }
    }

    /// Construct a cancelled `end` event omitting segment offset fields.
    #[must_use]
    pub fn cancelled_end(id: String) -> Self {
        Self::End {
            id,
            start: None,
            end: None,
            text: None,
            reason: None,
            status: "cancelled".to_owned(),
        }
    }

    /// Construct an `error` event.
    #[must_use]
    pub fn error(id: Option<String>, message: impl Into<String>) -> Self {
        Self::Error {
            id,
            message: message.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_identifiers_and_serde_agree() -> Result<(), Box<dyn Error>> {
        for name in WritingProfile::NAMES {
            let profile: WritingProfile = name.parse()?;
            assert_eq!(profile.as_str(), name);
            assert_eq!(serde_json::to_value(profile)?, name);
        }
        for name in TranscriptionMode::NAMES {
            let mode: TranscriptionMode = serde_json::from_value(name.into())?;
            assert_eq!(mode.to_string(), name);
        }
        assert!("unknown".parse::<WritingProfile>().is_err());
        assert!(WritingProfile::NAMES.contains(&WritingProfile::default().as_str()));
        assert!(TranscriptionMode::NAMES.contains(&TranscriptionMode::default().as_str()));
        Ok(())
    }

    #[test]
    fn one_rule_decides_which_terms_enter_a_dictionary() {
        for valid in ["a", " a ", "API\u{a0}REST", "10\u{202f}%", &"a".repeat(256)] {
            assert!(is_valid_term(valid), "{valid:?}");
        }
        for invalid in ["", "  ", "a\nb", "a\tb", "a\u{85}b", &"a".repeat(257)] {
            assert!(!is_valid_term(invalid), "{invalid:?}");
        }
        assert!(is_valid_dictionary(&vec!["a"; MAX_DICTIONARY_TERMS]));
        assert!(!is_valid_dictionary(&vec!["a"; MAX_DICTIONARY_TERMS + 1]));
        assert!(!is_valid_dictionary(&[""]));
    }

    #[test]
    fn one_rule_decides_valid_session_ids() {
        for valid in ["a", "cli-42", &"x".repeat(MAX_ID_BYTES)] {
            assert!(is_valid_id(valid), "{valid:?}");
        }
        for invalid in ["", "   ", "a\nb", "a\tb", &"x".repeat(MAX_ID_BYTES + 1)] {
            assert!(!is_valid_id(invalid), "{invalid:?}");
        }
    }

    #[test]
    fn correction_status_wire_and_serde_round_trip() -> Result<(), Box<dyn Error>> {
        for raw in [
            "ok",
            "disabled",
            "silence",
            "needs_review",
            "incomplete",
            "invalid",
            "context_too_long",
            "protected_value",
            "unavailable",
        ] {
            let status =
                CorrectionStatus::parse_wire(raw).ok_or_else(|| format!("missing status {raw}"))?;
            assert_eq!(status.as_str(), raw);
            assert_eq!(serde_json::to_value(status)?, raw);
            assert_eq!(
                serde_json::from_value::<CorrectionStatus>(raw.into())?,
                status
            );
        }
        assert_eq!(CorrectionStatus::parse_wire("unknown"), None);
        assert_eq!(CorrectionStatus::parse_wire("OK"), None);
        Ok(())
    }

    #[test]
    fn open_request_omits_absent_optional_fields() -> Result<(), Box<dyn Error>> {
        let req = OpenRequest {
            op: OpenOp::Open,
            id: "s1".to_owned(),
            profile: WritingProfile::Codex,
            mode: TranscriptionMode::Clean,
            correction: false,
            dictionary: vec!["Lexis".to_owned()],
            replacements: Vec::new(),
            first_preview_ms: None,
            preview_ms: None,
        };
        let value = serde_json::to_value(&req)?;
        assert_eq!(
            value,
            serde_json::json!({
                "op": "open",
                "id": "s1",
                "profile": "codex",
                "mode": "clean",
                "correction": false,
                "dictionary": ["Lexis"],
            })
        );
        let round_trip: OpenRequest = serde_json::from_value(value)?;
        assert_eq!(round_trip, req);
        Ok(())
    }

    #[test]
    fn server_event_wire_shapes_match_existing_contract() -> Result<(), Box<dyn Error>> {
        let cancelled = ServerEvent::cancelled_end("s1".to_owned());
        assert_eq!(
            serde_json::to_value(&cancelled)?,
            serde_json::json!({"kind": "end", "id": "s1", "status": "cancelled"})
        );
        assert_eq!(cancelled.kind(), "end");
        assert_eq!(cancelled.id(), Some("s1"));

        let error = ServerEvent::error(None, "worker busy");
        assert_eq!(
            serde_json::to_value(&error)?,
            serde_json::json!({"kind": "error", "id": null, "message": "worker busy"})
        );
        assert_eq!(error.kind(), "error");
        assert_eq!(error.id(), None);

        let opened = ServerEvent::Opened {
            id: "s1".to_owned(),
            dictionary_size: 1,
            profile_terms_added: 0,
            replacement_count: None,
            mode: TranscriptionMode::Clean,
            correction: false,
            correction_ready: false,
        };
        let value = serde_json::to_value(&opened)?;
        assert!(value.get("replacement_count").is_none());
        assert_eq!(serde_json::from_value::<ServerEvent>(value)?, opened);

        let final_ev = ServerEvent::Final {
            id: "s1".to_owned(),
            text: "ok".to_owned(),
            status: CorrectionStatus::Ok,
            correction_ms: 1.5,
            early_jobs: 0,
            prefix_attempts: Some(2),
            prefix_reused: Some(1),
            prefix_rejected: Some(0),
            protected_fallback_blocks: Some(0),
        };
        let value = serde_json::to_value(&final_ev)?;
        assert_eq!(value["kind"], "final");
        assert_eq!(value["status"], "ok");
        assert_eq!(value["prefix_attempts"], 2);
        assert_eq!(serde_json::from_value::<ServerEvent>(value)?, final_ev);

        let health = HealthResponse {
            ready: true,
            busy: false,
            language: "fr".to_owned(),
            language_pack: Some(LanguagePackInfo {
                code: "fr".to_owned(),
                version: 1,
                source: PackSource::Builtin,
            }),
            proofreader: true,
            progressive: true,
            profile_count: 1,
            load_ms: 42,
        };
        assert_eq!(
            serde_json::from_value::<HealthResponse>(serde_json::to_value(&health)?)?,
            health
        );
        Ok(())
    }
}
