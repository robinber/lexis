//! Tunable behaviour of one server process.
//!
//! Every value has a default, so an empty object is a valid file. A JSON file
//! passed with `--config` replaces any subset of the sections below.

use std::{error::Error, fmt, io, path::Path, time::Duration};

use serde::{Deserialize, Serialize};

use crate::{
    input::{object, read_regular},
    prompts::TranscriptionMode,
    streaming::{FRAME, Policy, Segmenter, StreamError, ms_to_samples},
};

/// Largest term bias, in logits. Larger values only force terms into the text.
pub const MAX_BIAS: f32 = 20.0;

/// Maximum size of a configuration file.
pub const MAX_CONFIG_BYTES: usize = 64 * 1024;

pub use lexis_protocol::MIN_PREVIEW_MS;

/// Where audio is cut into segments.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Segmentation {
    /// Whether a pause can end a segment before the hard limit.
    pub policy: Policy,
    /// Shortest segment a pause can end, in milliseconds.
    pub min_ms: u32,
    /// Hard segment length, in milliseconds.
    pub max_ms: u32,
    /// PCM16 RMS at or below which a 20 ms frame counts as quiet.
    pub threshold: f64,
    /// Longest quiet residue after a pause that is dropped without recognition.
    pub quiet_tail_ms: u32,
}

impl Default for Segmentation {
    fn default() -> Self {
        Self {
            policy: Policy::Pause,
            min_ms: 3_700,
            max_ms: 9_000,
            threshold: 115.0,
            quiet_tail_ms: 100,
        }
    }
}

/// What one transcription mode enables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModePolicy {
    /// Quiet duration that ends a segment, in milliseconds.
    pub quiet_ms: u32,
    /// Add the terms of the session's writing profile to its dictionary.
    pub profile_terms: bool,
    /// Offer the previous preview's tokens as a draft for the next decode.
    pub reuse_drafts: bool,
    /// Proofread complete sentences before the end of the dictation.
    pub progressive: bool,
}

/// The policy of each transcription mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Modes {
    /// Policy of `clean` sessions.
    #[serde(deserialize_with = "object")]
    pub clean: ModePolicy,
    /// Policy of `verbatim` sessions.
    #[serde(deserialize_with = "object")]
    pub verbatim: ModePolicy,
}

impl Default for Modes {
    fn default() -> Self {
        Self {
            clean: ModePolicy {
                quiet_ms: 440,
                profile_terms: true,
                reuse_drafts: true,
                progressive: true,
            },
            verbatim: ModePolicy {
                quiet_ms: 240,
                profile_terms: false,
                reuse_drafts: false,
                progressive: false,
            },
        }
    }
}

/// Preview cadence of a session that does not request its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Preview {
    /// Delay before the first preview of a dictation, in milliseconds.
    pub first_ms: u32,
    /// Interval between later previews, in milliseconds.
    pub interval_ms: u32,
}

impl Default for Preview {
    fn default() -> Self {
        Self {
            first_ms: 240,
            interval_ms: 480,
        }
    }
}

/// How strongly the decoder favours the session dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TermBias {
    /// Scale of every bonus, in logits. Zero disables the bias altogether.
    pub strength: f32,
    /// Relative bonus of the first token of a term.
    pub start_score: f32,
    /// Relative bonus of each later token, before its depth bonus.
    pub depth_scaling: f32,
}

impl Default for TermBias {
    fn default() -> Self {
        Self {
            strength: 3.0,
            start_score: 1.0,
            depth_scaling: 1.0,
        }
    }
}

/// Requests sent to the speech model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Speech {
    /// Generated tokens per segment decode, including the end token.
    pub max_tokens: usize,
    /// Length of the silent audio decoded once per mode at startup.
    pub warmup_ms: u32,
    /// Time allowed for each startup decode, in milliseconds.
    pub warmup_timeout_ms: u64,
    /// Favour the session dictionary while decoding.
    #[serde(deserialize_with = "object")]
    pub bias: TermBias,
}

impl Default for Speech {
    fn default() -> Self {
        Self {
            max_tokens: 96,
            warmup_ms: 500,
            warmup_timeout_ms: 30_000,
            bias: TermBias::default(),
        }
    }
}

/// Output token allowance of one proofreading request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Budget {
    /// Characters assumed per input token when estimating the input length.
    pub chars_per_token: usize,
    /// Output tokens allowed per estimated input token.
    pub growth: usize,
    /// Output tokens added to every request.
    pub margin: usize,
    /// Smallest allowance.
    pub min: usize,
    /// Largest allowance.
    pub max: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            chars_per_token: 3,
            growth: 2,
            margin: 32,
            min: 64,
            max: 1024,
        }
    }
}

impl Budget {
    /// Estimate the input tokens of `raw`, at least one.
    #[must_use]
    pub fn input_tokens(&self, raw: &str) -> usize {
        raw.chars()
            .count()
            .div_ceil(self.chars_per_token.max(1))
            .max(1)
    }

    /// Output tokens allowed for proofreading `raw`.
    #[must_use]
    pub fn output_tokens(&self, raw: &str) -> usize {
        self.input_tokens(raw)
            .saturating_mul(self.growth)
            .saturating_add(self.margin)
            .clamp(self.min, self.max)
    }
}

/// Requests sent to the proofreading model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Proofreading {
    /// Expected `general.architecture` of the model file.
    pub architecture: String,
    /// Context window allocated for one request, in tokens.
    pub context_tokens: usize,
    /// Draft repeated n-grams and verify them in one pass. The answer is the
    /// same greedy text with or without drafts.
    pub speculative: bool,
    /// Output token allowance.
    #[serde(deserialize_with = "object")]
    pub budget: Budget,
    /// Time allowed for one request, including waiting for the model.
    pub request_ms: u64,
    /// Time allowed to reload the model after a failure.
    pub recovery_ms: u64,
    /// Time allowed for all corrections after the raw transcript is sent.
    pub release_ms: u64,
}

impl Default for Proofreading {
    fn default() -> Self {
        Self {
            architecture: "qwen35".to_owned(),
            context_tokens: 4096,
            speculative: true,
            budget: Budget::default(),
            request_ms: 30_000,
            recovery_ms: 10_000,
            release_ms: 15_000,
        }
    }
}

/// Limits on each phase of a connection and on startup, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Timeouts {
    /// Loading and warming up every model.
    pub startup_ms: u64,
    /// Receiving the `open` request after the connection is accepted.
    pub first_message_ms: u64,
    /// Opening the session once its request is accepted.
    pub open_ms: u64,
    /// Silence between two client messages during a dictation.
    pub idle_ms: u64,
    /// Delivering the remaining events after `finish`.
    pub drain_ms: u64,
    /// Writing one event to the client.
    pub write_ms: u64,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            startup_ms: 600_000,
            first_message_ms: 10_000,
            open_ms: 30_000,
            idle_ms: 60_000,
            drain_ms: 45_000,
            write_ms: 5_000,
        }
    }
}

/// Every tunable value of the server.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct Config {
    /// Where audio is cut into segments.
    pub segmentation: Segmentation,
    /// What each transcription mode enables.
    pub modes: Modes,
    /// Default preview cadence.
    pub preview: Preview,
    /// Speech model requests.
    pub speech: Speech,
    /// Proofreading model requests.
    pub proofreading: Proofreading,
    /// Connection and startup limits.
    pub timeouts: Timeouts,
}

impl<'de> Deserialize<'de> for Config {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw: RawConfig = object(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawConfig {
    #[serde(deserialize_with = "object")]
    segmentation: Segmentation,
    #[serde(deserialize_with = "object")]
    modes: Modes,
    #[serde(deserialize_with = "object")]
    preview: Preview,
    #[serde(deserialize_with = "object")]
    speech: Speech,
    #[serde(deserialize_with = "object")]
    proofreading: Proofreading,
    #[serde(deserialize_with = "object")]
    timeouts: Timeouts,
}

impl TryFrom<RawConfig> for Config {
    type Error = ConfigError;

    fn try_from(raw: RawConfig) -> Result<Self, Self::Error> {
        let config = Self {
            segmentation: raw.segmentation,
            modes: raw.modes,
            preview: raw.preview,
            speech: raw.speech,
            proofreading: raw.proofreading,
            timeouts: raw.timeouts,
        };
        config.validate()?;
        Ok(config)
    }
}

/// A configuration file that cannot be used.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConfigError {
    /// The file could not be read.
    Io(io::Error),
    /// The file is not a JSON object of known sections and fields.
    ///
    /// Only the position is kept, so file content never reaches a log.
    Json {
        /// 1-based line reported by the JSON parser.
        line: usize,
        /// 1-based column reported by the JSON parser.
        column: usize,
    },
    /// A value is outside the range the named setting accepts.
    Invalid(&'static str),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(_) => f.write_str("cannot read the configuration file"),
            Self::Json { line, column } => {
                write!(f, "invalid configuration at line {line}, column {column}")
            }
            Self::Invalid(setting) => write!(f, "invalid configuration value: {setting}"),
        }
    }
}

impl Error for ConfigError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(source) => Some(source),
            Self::Json { .. } | Self::Invalid(_) => None,
        }
    }
}

const fn millis(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

impl Timeouts {
    /// Limit on loading and warming up every model.
    #[must_use]
    pub const fn startup(&self) -> Duration {
        millis(self.startup_ms)
    }

    /// Limit on receiving the `open` request.
    #[must_use]
    pub const fn first_message(&self) -> Duration {
        millis(self.first_message_ms)
    }

    /// Limit on opening an accepted session.
    #[must_use]
    pub const fn open(&self) -> Duration {
        millis(self.open_ms)
    }

    /// Limit on silence between two client messages.
    #[must_use]
    pub const fn idle(&self) -> Duration {
        millis(self.idle_ms)
    }

    /// Limit on delivering the remaining events after `finish`.
    #[must_use]
    pub const fn drain(&self) -> Duration {
        millis(self.drain_ms)
    }

    /// Limit on writing one event.
    #[must_use]
    pub const fn write(&self) -> Duration {
        millis(self.write_ms)
    }
}

impl Proofreading {
    /// Limit on one request.
    #[must_use]
    pub const fn request(&self) -> Duration {
        millis(self.request_ms)
    }

    /// Limit on reloading the model.
    #[must_use]
    pub const fn recovery(&self) -> Duration {
        millis(self.recovery_ms)
    }

    /// Limit on all corrections after the raw transcript.
    #[must_use]
    pub const fn release(&self) -> Duration {
        millis(self.release_ms)
    }
}

impl Segmentation {
    /// Longest segment the segmenter can commit, in samples: the limit
    /// rounded up to a whole 20 ms frame.
    #[must_use]
    pub const fn max_segment_samples(&self) -> usize {
        ms_to_samples(self.max_ms)
            .div_ceil(FRAME)
            .saturating_mul(FRAME)
    }
}

impl Speech {
    /// Length of the startup audio in samples, or `None` if it overflows.
    #[must_use]
    pub const fn warmup_samples(&self) -> Option<usize> {
        (self.warmup_ms as usize).checked_mul(lexis_protocol::SAMPLE_RATE / 1000)
    }

    /// Limit on each startup decode.
    #[must_use]
    pub const fn warmup_timeout(&self) -> Duration {
        millis(self.warmup_timeout_ms)
    }
}

impl Config {
    /// Parse and validate a configuration from JSON bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Json`] for anything but one object of known
    /// fields, or [`ConfigError::Invalid`] naming the first rejected setting.
    pub fn parse(bytes: &[u8]) -> Result<Self, ConfigError> {
        let json = |error: serde_json::Error| ConfigError::Json {
            line: error.line(),
            column: error.column(),
        };
        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        let raw: RawConfig = object(&mut deserializer).map_err(json)?;
        deserializer.end().map_err(json)?;
        Self::try_from(raw)
    }

    /// Read, parse and validate a configuration file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] for an unreadable or oversized file, or
    /// the errors of [`Self::parse`].
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        Self::parse(&read_regular(path, MAX_CONFIG_BYTES).map_err(ConfigError::Io)?)
    }

    /// Check every range and the relations between settings.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Invalid`] naming the first rejected setting.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let invalid = |setting| Err(ConfigError::Invalid(setting));
        for mode in [TranscriptionMode::Clean, TranscriptionMode::Verbatim] {
            if self.segmenter(mode).is_err() {
                return invalid("segmentation");
            }
        }
        if self.segmentation.quiet_tail_ms > self.segmentation.max_ms {
            return invalid("segmentation");
        }
        if self.preview.first_ms < MIN_PREVIEW_MS || self.preview.interval_ms < MIN_PREVIEW_MS {
            return invalid("preview");
        }
        if self.speech.max_tokens == 0
            || self.speech.warmup_ms == 0
            || self.speech.warmup_timeout_ms == 0
        {
            return invalid("speech");
        }
        let bias = self.speech.bias;
        if [bias.strength, bias.start_score, bias.depth_scaling]
            .iter()
            .any(|bonus| !(0.0..=MAX_BIAS).contains(bonus))
        {
            return invalid("speech.bias");
        }
        let budget = &self.proofreading.budget;
        if budget.chars_per_token == 0
            || budget.growth == 0
            || budget.min == 0
            || budget.min > budget.max
            || budget.max > self.proofreading.context_tokens
        {
            return invalid("proofreading.budget");
        }
        let proofreading = &self.proofreading;
        if proofreading.architecture.is_empty()
            || proofreading.architecture.trim() != proofreading.architecture
            || proofreading.architecture.contains(char::is_control)
            || proofreading.context_tokens == 0
            || proofreading.request_ms == 0
            || proofreading.recovery_ms == 0
            || proofreading.release_ms == 0
        {
            return invalid("proofreading");
        }
        let timeouts = &self.timeouts;
        if [
            timeouts.startup_ms,
            timeouts.first_message_ms,
            timeouts.open_ms,
            timeouts.idle_ms,
            timeouts.drain_ms,
            timeouts.write_ms,
        ]
        .contains(&0)
        {
            return invalid("timeouts");
        }
        // The client must still receive the final text after the last correction.
        if proofreading.release_ms >= timeouts.drain_ms {
            return invalid("proofreading.release_ms must be below timeouts.drain_ms");
        }
        Ok(())
    }

    /// The policy of `mode`.
    #[must_use]
    pub const fn mode(&self, mode: TranscriptionMode) -> ModePolicy {
        match mode {
            TranscriptionMode::Clean => self.modes.clean,
            TranscriptionMode::Verbatim => self.modes.verbatim,
        }
    }

    /// Build the segmenter of a session in `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::InvalidSegmentationConfig`] for bounds the
    /// segmenter rejects.
    pub fn segmenter(&self, mode: TranscriptionMode) -> Result<Segmenter, StreamError> {
        let segmentation = &self.segmentation;
        Segmenter::new(
            segmentation.policy,
            segmentation.min_ms,
            segmentation.max_ms,
            self.mode(mode).quiet_ms,
            segmentation.threshold,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_object_is_the_default_configuration() -> Result<(), ConfigError> {
        let config = Config::parse(b"{}")?;
        assert_eq!(config, Config::default());
        config.validate()
    }

    #[test]
    fn the_example_file_lists_every_default() -> Result<(), Box<dyn Error>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/config.json");
        let listed: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        assert_eq!(listed, serde_json::to_value(Config::default())?);
        assert_eq!(Config::load(&path)?, Config::default());
        Ok(())
    }

    #[test]
    fn a_file_overrides_only_the_fields_it_names() -> Result<(), ConfigError> {
        let config = Config::parse(
            br#"{"segmentation": {"max_ms": 12000, "policy": "fixed"},
                 "proofreading": {"budget": {"max": 512}},
                 "modes": {"verbatim": {"quiet_ms": 300, "profile_terms": true,
                                        "reuse_drafts": false, "progressive": true}}}"#,
        )?;
        assert_eq!(config.segmentation.max_ms, 12_000);
        assert_eq!(config.segmentation.policy, Policy::Fixed);
        assert_eq!(config.segmentation.min_ms, Segmentation::default().min_ms);
        assert_eq!(config.proofreading.budget.max, 512);
        assert_eq!(config.proofreading.budget.min, Budget::default().min);
        assert!(config.mode(TranscriptionMode::Verbatim).progressive);
        assert_eq!(config.modes.clean, Modes::default().clean);
        Ok(())
    }

    #[test]
    fn unknown_fields_other_shapes_and_bad_ranges_are_rejected() {
        for invalid in [
            &b"[]"[..],
            b"null",
            b"{} {}",
            br#"{"unknown": 1}"#,
            br#"{"segmentation": {"minimum": 1}}"#,
            br#"{"modes": {"clean": {"quiet_ms": 440}}}"#,
            br#"{"preview": [240, 480]}"#,
            br#"{"modes": {"clean": [240, false, false, false]}}"#,
            br#"{"proofreading": {"budget": [3, 2, 32, 64, 1024]}}"#,
            br#"{"segmentation": {"min_ms": 9000}}"#,
            br#"{"segmentation": {"quiet_tail_ms": 9001}}"#,
            br#"{"modes": {"clean": {"quiet_ms": 0, "profile_terms": true,
                "reuse_drafts": true, "progressive": true}}}"#,
            br#"{"preview": {"first_ms": 19}}"#,
            br#"{"speech": {"max_tokens": 0}}"#,
            br#"{"speech": {"bias": {"strength": -1}}}"#,
            br#"{"speech": {"bias": {"start_score": 20.5}}}"#,
            br#"{"speech": {"bias": [2, 0]}}"#,
            br#"{"proofreading": {"budget": {"min": 2000}}}"#,
            br#"{"proofreading": {"budget": {"growth": 0}}}"#,
            br#"{"proofreading": {"context_tokens": 512, "budget": {"max": 513}}}"#,
            br#"{"proofreading": {"architecture": ""}}"#,
            br#"{"proofreading": {"architecture": " qwen35"}}"#,
            br#"{"proofreading": {"architecture": "qwen35 "}}"#,
            br#"{"proofreading": {"release_ms": 45000}}"#,
            br#"{"timeouts": {"write_ms": 0}}"#,
        ] {
            assert!(
                Config::parse(invalid).is_err(),
                "{}",
                String::from_utf8_lossy(invalid)
            );
            assert!(
                serde_json::from_slice::<Config>(invalid).is_err(),
                "serde_json bypassed validation for {}",
                String::from_utf8_lossy(invalid)
            );
        }
        assert!(matches!(
            Config::parse(br#"{"proofreading": {"budget": {"growth": 0}}}"#),
            Err(ConfigError::Invalid("proofreading.budget"))
        ));
        let message = Config::parse(br#"{"secret-field": 1}"#)
            .map_or_else(|error| error.to_string(), |_| String::new());
        assert!(message.starts_with("invalid configuration at line 1"));
        assert!(!message.contains("secret"));
    }

    #[test]
    fn the_longest_segment_is_the_limit_rounded_up_to_a_frame() -> Result<(), StreamError> {
        for max_ms in [21, 9_000, 35_000, 35_001] {
            let segmentation = Segmentation {
                policy: Policy::Fixed,
                min_ms: 20,
                max_ms,
                ..Segmentation::default()
            };
            let mut segmenter = Segmenter::new(Policy::Fixed, 20, max_ms, 20, 0.0)?;
            let frame = vec![1u8; 2 * FRAME];
            while segmenter.append(&frame)?.is_none() {}
            assert_eq!(
                segmenter.len_samples(),
                segmentation.max_segment_samples(),
                "{max_ms}"
            );
        }
        assert_eq!(
            Segmentation {
                max_ms: u32::MAX,
                ..Segmentation::default()
            }
            .max_segment_samples()
                % FRAME,
            0
        );
        Ok(())
    }

    #[test]
    fn the_output_allowance_follows_the_input_length() {
        let budget = Budget::default();
        for (raw, input, output) in [
            ("", 1, 64),
            ("abc", 1, 64),
            ("abcd", 2, 64),
            (&"é".repeat(300), 100, 232),
            (&"a".repeat(3000), 1000, 1024),
        ] {
            assert_eq!(budget.input_tokens(raw), input);
            assert_eq!(budget.output_tokens(raw), output);
        }
    }
}
