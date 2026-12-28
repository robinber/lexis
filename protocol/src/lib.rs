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

// A frame fits in one audio message, which holds whole samples and stays
// below the transport's message limit.
const _: () = assert!(
    FRAME_BYTES <= MAX_AUDIO_MESSAGE_BYTES
        && MAX_AUDIO_MESSAGE_BYTES.is_multiple_of(2)
        && MAX_AUDIO_MESSAGE_BYTES <= MAX_TEXT_MESSAGE_BYTES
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
}
