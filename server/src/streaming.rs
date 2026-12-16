//! Incremental 16 kHz PCM16 segmentation and the streaming driver.

mod decoder;
mod processor;
mod segmenter;
#[cfg(test)]
mod tests;

use std::{error::Error, fmt};

pub use decoder::{DecodedSegment, RawBackend, RawDecode, RetryDecoder, SegmentRecognizer};
pub use processor::{AudioObserver, StreamConfig, StreamProcessor, stream_packets};
pub(crate) use segmenter::ms_to_samples;
pub use segmenter::{BoundaryReason, Policy, SegmentStatus, Segmenter, Update, UpdateKind};

pub use lexis_protocol::FRAME_BYTES;
/// Audio sample rate in Hz (mono PCM16).
pub use lexis_protocol::SAMPLE_RATE as RATE;

/// Samples per 20 ms framing step.
pub const FRAME: usize = FRAME_BYTES / 2;

/// Errors returned by segmentation and streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamError {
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
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
        }
    }
}

impl Error for StreamError {}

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
