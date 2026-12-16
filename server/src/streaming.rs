//! Incremental 16 kHz PCM16 dictation segmentation, streaming, and draft continuation.

mod decoder;
mod processor;
mod segmenter;
#[cfg(test)]
mod tests;

use std::{error::Error, fmt};

pub use decoder::{DecodedSegment, RawBackend, RawDecode, RetryDecoder, SegmentRecognizer};
pub use processor::{AudioObserver, StreamConfig, StreamProcessor, stream_packets};
pub use segmenter::{BoundaryReason, Policy, SegmentStatus, Segmenter, Update, UpdateKind};

/// Audio sample rate in Hz (mono 16 kHz PCM16).
pub const RATE: usize = 16_000;
/// Samples per 20 ms framing step.
pub const FRAME: usize = 320;
/// Bytes per 20 ms little-endian PCM16 frame.
pub const FRAME_BYTES: usize = 2 * FRAME;
/// 100 ms of residual noise after an established pause.
pub const QUIET_TAIL_SAMPLES: usize = RATE / 10;
/// Default silence duration (ms) for `clean` mode pause detection.
pub const CLEAN_QUIET_MS: u32 = 440;
/// Default silence duration (ms) for `verbatim` mode pause detection.
pub const VERBATIM_QUIET_MS: u32 = 240;
/// Default minimum segment duration (ms) before a pause can split.
pub const DEFAULT_MIN_MS: u32 = 3_700;
/// Default hard segment duration limit (ms).
pub const DEFAULT_MAX_MS: u32 = 9_000;
/// Default initial preview interval (ms).
pub const DEFAULT_FIRST_PREVIEW_MS: u32 = 240;
/// Default steady-state preview interval (ms).
pub const DEFAULT_PREVIEW_MS: u32 = 480;
/// Default PCM16 RMS silence threshold.
pub const DEFAULT_THRESHOLD: f64 = 115.0;

/// Errors returned by draft planning, segmentation, and streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamError {
    /// Draft and prediction slices are empty or mismatched in length.
    InvalidDraft,
    /// Invalid segmentation policy or parameter bounds.
    InvalidSegmentationConfig,
    /// Preview interval is not positive.
    InvalidPreviewInterval,
    /// PCM frame is empty, oversized, or has an odd byte count.
    InvalidFrame,
    /// Input capture packet exceeded [`FRAME_BYTES`].
    PacketTooLarge {
        /// Actual packet byte length.
        len: usize,
        /// Maximum allowed packet byte length.
        max: usize,
    },
    /// Stream ended with an unpaired trailing PCM byte.
    UnpairedTrailingByte,
    /// Underlying capture source reported a failure.
    Capture(String),
    /// Underlying recognizer reported a failure.
    Decode(String),
    /// Stream was already terminated by a prior error and cannot be reused.
    Terminated,
    /// Spawning a background streaming thread failed.
    ThreadSpawn(String),
    /// Capture producer thread panicked before closing the stream cleanly.
    CapturePanicked,
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDraft => f.write_str("expected nonempty draft and matching predictions"),
            Self::InvalidSegmentationConfig => f.write_str("invalid segmentation configuration"),
            Self::InvalidPreviewInterval => f.write_str("preview interval must be positive"),
            Self::InvalidFrame => f.write_str("incomplete or oversized PCM frame"),
            Self::PacketTooLarge { len, max } => {
                write!(
                    f,
                    "input capture packet of {len} bytes exceeds {max}-byte limit"
                )
            }
            Self::UnpairedTrailingByte => f.write_str("unpaired byte at end of PCM16 stream"),
            Self::Capture(msg) => write!(f, "capture error: {msg}"),
            Self::Decode(msg) => write!(f, "decode error: {msg}"),
            Self::Terminated => f.write_str("stream already terminated after an error"),
            Self::ThreadSpawn(msg) => write!(f, "failed to spawn streaming thread: {msg}"),
            Self::CapturePanicked => f.write_str("capture producer thread panicked"),
        }
    }
}

impl Error for StreamError {}

// ---------------------------------------------------------------------------
// Draft verification and continuation planning
// ---------------------------------------------------------------------------

/// Return the longest matching prefix of `draft` against `predictions`, stopping
/// at the first mismatch or immediately after `eos`.
///
/// # Errors
///
/// Returns [`StreamError::InvalidDraft`] when `draft` and `predictions` differ
/// in length.
pub fn accepted_tokens(
    draft: &[u32],
    predictions: &[u32],
    eos: u32,
) -> Result<Vec<u32>, StreamError> {
    if draft.len() != predictions.len() {
        return Err(StreamError::InvalidDraft);
    }
    let mut accepted = Vec::new();
    for (&token, &prediction) in draft.iter().zip(predictions.iter()) {
        if prediction != token {
            break;
        }
        accepted.push(token);
        if token == eos {
            break;
        }
    }
    Ok(accepted)
}

/// KV-cache state after verifying a draft in one causal decoder pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Continuation {
    /// Accepted prefix tokens plus any free greedy mismatch replacement.
    pub tail: Vec<u32>,
    /// Number of draft tokens verified before the first mismatch or EOS.
    pub verified: usize,
    /// Next token to feed into the autoregressive step loop, or `None` if finished.
    pub next_token: Option<u32>,
    /// Next decoder cache position index.
    pub next_pos: usize,
    /// Number of stale draft KV-cache slots to crop before continuing.
    pub crop_stale: usize,
}

/// Compute accepted tokens, free mismatch replacement, and stale KV slots to drop.
///
/// The verification pass fed
/// `prefix + draft[..draft.len() - 1]` into the self-attention cache, producing
/// greedy `predictions` aligned with `draft`.
///
/// # Errors
///
/// Returns [`StreamError::InvalidDraft`] if `draft` is empty or differs in
/// length from `predictions`.
pub fn plan_continuation(
    prefix_len: usize,
    draft: &[u32],
    predictions: &[u32],
    eos: u32,
    max_new_tokens: usize,
) -> Result<Continuation, StreamError> {
    if draft.is_empty() || draft.len() != predictions.len() {
        return Err(StreamError::InvalidDraft);
    }
    let mut tail = accepted_tokens(draft, predictions, eos)?;
    tail.truncate(max_new_tokens);
    let verified = tail.len();
    if tail.last().copied() == Some(eos) || tail.len() >= max_new_tokens {
        return Ok(Continuation {
            tail,
            verified,
            next_token: None,
            next_pos: prefix_len.saturating_add(verified),
            crop_stale: 0,
        });
    }
    if verified < draft.len() {
        let Some(&replacement) = predictions.get(verified) else {
            return Err(StreamError::InvalidDraft);
        };
        tail.push(replacement);
        if replacement == eos || tail.len() >= max_new_tokens {
            return Ok(Continuation {
                tail,
                verified,
                next_token: None,
                next_pos: prefix_len.saturating_add(verified).saturating_add(1),
                crop_stale: 0,
            });
        }
        let next_pos = prefix_len.saturating_add(verified);
        let stale = draft.len().saturating_sub(1).saturating_sub(verified);
        return Ok(Continuation {
            tail,
            verified,
            next_token: Some(replacement),
            next_pos,
            crop_stale: stale,
        });
    }
    // Every draft token matched without EOS; draft[draft.len() - 1] has not been
    // written into the KV cache yet.
    let last_token = tail.last().copied();
    Ok(Continuation {
        tail,
        verified,
        next_token: last_token,
        next_pos: prefix_len.saturating_add(verified.saturating_sub(1)),
        crop_stale: 0,
    })
}

#[cfg(test)]
mod test_support {
    use super::{DecodedSegment, SegmentRecognizer, StreamError};

    pub(super) struct FnRecognizer<F>(pub(super) F);

    impl<F> SegmentRecognizer for FnRecognizer<F>
    where
        F: FnMut(&[u8], bool) -> Result<DecodedSegment, StreamError>,
    {
        fn decode(
            &mut self,
            pcm: &[u8],
            final_decode: bool,
        ) -> Result<DecodedSegment, StreamError> {
            (self.0)(pcm, final_decode)
        }
    }

    pub(super) fn pcm_sample(value: i16, count: usize) -> Vec<u8> {
        let bytes = value.to_le_bytes();
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            out.extend_from_slice(&bytes);
        }
        out
    }
}
