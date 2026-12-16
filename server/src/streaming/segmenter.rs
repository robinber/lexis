//! Pause and hard-limit PCM16 audio segmentation and stream update types.

use serde::{Deserialize, Serialize};

use crate::prompts::TranscriptionMode;

use super::{
    CLEAN_QUIET_MS, DEFAULT_MAX_MS, DEFAULT_MIN_MS, DEFAULT_THRESHOLD, FRAME, RATE, StreamError,
    VERBATIM_QUIET_MS,
};

/// Segmentation splitting policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    /// Split on trailing silence after `min_ms`, or at hard `max_ms`.
    #[default]
    Pause,
    /// Split strictly at `max_ms` (and on release).
    Fixed,
}

/// Reason a segment was committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoundaryReason {
    /// Quiet period exceeded `quiet_ms` after `min_ms`.
    Pause,
    /// Segment reached `max_ms`.
    Limit,
    /// Stream finished and flushed remaining buffered audio.
    Release,
}

impl BoundaryReason {
    /// Return the wire/trace string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pause => "pause",
            Self::Limit => "limit",
            Self::Release => "release",
        }
    }
}

/// Kind of streaming update emitted by the segmenter driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateKind {
    /// Replaces only the active uncommitted segment.
    Preview,
    /// Appends a finalized segment to the session transcript.
    Commit,
    /// Marks a segment whose final decode remained unresolved after retry.
    Review,
    /// Marks the end of the audio stream (carries no repeated text).
    End,
}

impl UpdateKind {
    /// Return the wire/trace string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Commit => "commit",
            Self::Review => "review",
            Self::End => "end",
        }
    }
}

/// Quality/handling status attached to a decoded or skipped segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentStatus {
    /// Standard decode without retry or suppression.
    #[default]
    Normal,
    /// Short quiet residue after a pause kept in timeline without ASR.
    QuietTail,
    /// Initial final decode failed and fallback decode without dictionary succeeded.
    RetriedEmpty,
    /// Final decode remained invalid even after fallback (triggers `review`).
    Unresolved,
}

impl SegmentStatus {
    /// Return the wire/trace string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::QuietTail => "quiet_tail",
            Self::RetriedEmpty => "retried_empty",
            Self::Unresolved => "unresolved",
        }
    }
}

/// One incremental update emitted by streaming segmentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Update {
    /// Update category (`preview`, `commit`, `review`, `end`).
    pub kind: UpdateKind,
    /// Inclusive start offset in absolute 16 kHz samples.
    pub start: usize,
    /// Exclusive end offset in absolute 16 kHz samples.
    pub end: usize,
    /// Transcript text for this segment (empty for `end`, silence, `quiet_tail`, or `review`).
    pub text: String,
    /// Commit boundary reason (`None` for `preview` and `end`).
    pub reason: Option<BoundaryReason>,
    /// Segment decode status.
    pub status: SegmentStatus,
}

impl Update {
    /// Construct a preview update.
    #[must_use]
    pub fn preview(start: usize, end: usize, text: impl Into<String>) -> Self {
        Self {
            kind: UpdateKind::Preview,
            start,
            end,
            text: text.into(),
            reason: None,
            status: SegmentStatus::Normal,
        }
    }

    /// Construct a commit update.
    #[must_use]
    pub fn commit(
        start: usize,
        end: usize,
        text: impl Into<String>,
        reason: Option<BoundaryReason>,
        status: SegmentStatus,
    ) -> Self {
        Self {
            kind: UpdateKind::Commit,
            start,
            end,
            text: text.into(),
            reason,
            status,
        }
    }

    /// Construct a review update for an unresolved segment.
    #[must_use]
    pub fn review(
        start: usize,
        end: usize,
        text: impl Into<String>,
        reason: Option<BoundaryReason>,
        status: SegmentStatus,
    ) -> Self {
        Self {
            kind: UpdateKind::Review,
            start,
            end,
            text: text.into(),
            reason,
            status,
        }
    }

    /// Construct a stream-end update.
    #[must_use]
    pub fn end(offset: usize) -> Self {
        Self {
            kind: UpdateKind::End,
            start: offset,
            end: offset,
            text: String::new(),
            reason: None,
            status: SegmentStatus::Normal,
        }
    }
}

#[inline]
pub(super) fn ms_to_samples(ms: u32) -> usize {
    let exact = ((RATE as f64) * f64::from(ms) / 1000.0).round_ties_even();
    if exact <= 0.0 { 0 } else { exact as usize }
}

/// Stateful 20 ms PCM16 pause and hard-limit segmenter.
#[derive(Debug, Clone)]
pub struct Segmenter {
    policy: Policy,
    min_samples: usize,
    max_samples: usize,
    quiet_samples: usize,
    threshold: f64,
    buffer: Vec<u8>,
    quiet: usize,
    start: usize,
    nonzero: bool,
}

impl Segmenter {
    /// Create a new segmenter after validating all parameter bounds.
    ///
    /// Requires `0 < min_ms < max_ms`, `0 < quiet_ms <= min_ms`, and finite
    /// `threshold >= 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::InvalidSegmentationConfig`] if any invariant fails.
    pub fn new(
        policy: Policy,
        min_ms: u32,
        max_ms: u32,
        quiet_ms: u32,
        threshold: f64,
    ) -> Result<Self, StreamError> {
        if min_ms == 0
            || min_ms >= max_ms
            || quiet_ms == 0
            || quiet_ms > min_ms
            || !threshold.is_finite()
            || threshold < 0.0
        {
            return Err(StreamError::InvalidSegmentationConfig);
        }
        Ok(Self {
            policy,
            min_samples: ms_to_samples(min_ms),
            max_samples: ms_to_samples(max_ms),
            quiet_samples: ms_to_samples(quiet_ms),
            threshold,
            buffer: Vec::new(),
            quiet: 0,
            start: 0,
            nonzero: false,
        })
    }

    /// Create a segmenter with default bounds (`3700 ms` min, `9000 ms` max,
    /// `240 ms` quiet, `115.0` RMS threshold) for the given [`Policy`].
    ///
    /// # Errors
    ///
    /// Never fails for valid built-in defaults.
    pub fn with_policy(policy: Policy) -> Result<Self, StreamError> {
        Self::new(
            policy,
            DEFAULT_MIN_MS,
            DEFAULT_MAX_MS,
            VERBATIM_QUIET_MS,
            DEFAULT_THRESHOLD,
        )
    }

    /// Create a pause segmenter configured for a [`TranscriptionMode`]
    /// (`440 ms` quiet for `Clean`, `240 ms` quiet for `Verbatim`).
    ///
    /// # Errors
    ///
    /// Never fails for valid built-in defaults.
    pub fn for_mode(mode: TranscriptionMode) -> Result<Self, StreamError> {
        let quiet_ms = match mode {
            TranscriptionMode::Clean => CLEAN_QUIET_MS,
            TranscriptionMode::Verbatim => VERBATIM_QUIET_MS,
        };
        Self::new(
            Policy::Pause,
            DEFAULT_MIN_MS,
            DEFAULT_MAX_MS,
            quiet_ms,
            DEFAULT_THRESHOLD,
        )
    }

    /// Return the active segmentation policy.
    #[must_use]
    pub const fn policy(&self) -> Policy {
        self.policy
    }

    /// Return the inclusive start sample of the current segment.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Return the exclusive end sample of the current segment.
    #[must_use]
    pub fn end(&self) -> usize {
        self.start + self.buffer.len() / 2
    }

    /// Return the sample count currently buffered in this segment.
    #[must_use]
    pub fn len_samples(&self) -> usize {
        self.buffer.len() / 2
    }

    /// Return the trailing quiet sample count in the current segment.
    #[must_use]
    pub const fn quiet(&self) -> usize {
        self.quiet
    }

    /// Return whether any non-zero PCM sample has been observed in this segment.
    #[must_use]
    pub const fn nonzero(&self) -> bool {
        self.nonzero
    }

    /// Return the buffered PCM16 bytes for the current segment.
    #[must_use]
    pub fn buffer(&self) -> &[u8] {
        &self.buffer
    }

    /// Append one reassembled PCM16 frame (1 to 320 whole samples) and return
    /// whether a `pause` or `limit` boundary was reached.
    ///
    /// Check the pause threshold before the duration limit.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::InvalidFrame`] if `frame` is empty, larger than
    /// [`FRAME_BYTES`](super::FRAME_BYTES), or has an odd byte count.
    pub fn append(&mut self, frame: &[u8]) -> Result<Option<BoundaryReason>, StreamError> {
        let samples = frame.len() / 2;
        if samples == 0 || samples > FRAME || !frame.len().is_multiple_of(2) {
            return Err(StreamError::InvalidFrame);
        }
        let mut sum_sq: i64 = 0;
        for &pair in frame.as_chunks::<2>().0 {
            let sample = i64::from(i16::from_le_bytes(pair));
            sum_sq += sample * sample;
        }
        let rms = (sum_sq as f64 / samples as f64).sqrt();
        self.buffer.extend_from_slice(frame);
        self.nonzero |= rms > 0.0;
        if rms <= self.threshold {
            self.quiet += samples;
        } else {
            self.quiet = 0;
        }
        let seg_len = self.len_samples();
        if self.policy == Policy::Pause
            && seg_len >= self.min_samples
            && self.quiet >= self.quiet_samples
        {
            return Ok(Some(BoundaryReason::Pause));
        }
        if seg_len >= self.max_samples {
            return Ok(Some(BoundaryReason::Limit));
        }
        Ok(None)
    }

    /// Advance the segment start cursor to the current end and clear buffered audio.
    pub fn reset(&mut self) {
        self.start = self.end();
        self.buffer.clear();
        self.quiet = 0;
        self.nonzero = false;
    }
}
