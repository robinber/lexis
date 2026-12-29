//! Incremental streaming driver and synchronous packet adapter.

use crate::config::{Preview, Segmentation};

use super::{
    BoundaryReason, FRAME_BYTES, SegmentRecognizer, SegmentStatus, Segmenter, StreamError, Update,
    UpdateKind, segmenter::ms_to_samples,
};

/// Callback observing each reassembled PCM16 frame (`flush = false`) and a
/// single flush call (`&[], true`) immediately before the `release` commit.
pub type AudioObserver<'a> = dyn FnMut(&[u8], bool) + 'a;

/// Configuration for [`StreamProcessor`].
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Segmenter governing pause/limit boundaries.
    pub segmenter: Segmenter,
    /// Interval between previews, in milliseconds.
    pub preview_ms: u32,
    /// Delay before the first preview of a dictation, or `preview_ms` when `None`.
    pub first_preview_ms: Option<u32>,
    /// Longest quiet residue after a pause that is dropped without recognition.
    pub quiet_tail_ms: u32,
}

impl StreamConfig {
    /// Use the default preview cadence and quiet tail with `segmenter`.
    #[must_use]
    pub fn new(segmenter: Segmenter) -> Self {
        let preview = Preview::default();
        Self {
            segmenter,
            preview_ms: preview.interval_ms,
            first_preview_ms: Some(preview.first_ms),
            quiet_tail_ms: Segmentation::default().quiet_tail_ms,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Active,
    Closed,
    Cancelled,
    Errored,
}

/// Deterministic incremental streaming state machine.
///
/// Reassembles arbitrarily split capture packets of at most [`FRAME_BYTES`]
/// into 20 ms PCM16 frames, enforces preview cadence and backlog suppression,
/// skips recognition of digital silence and quiet tails, and drives an
/// optional audio observer.
pub struct StreamProcessor<R: SegmentRecognizer> {
    segmenter: Segmenter,
    recognizer: R,
    step: usize,
    next_interval: usize,
    quiet_tail: usize,
    pending: Vec<u8>,
    last_end: Option<usize>,
    last_text: String,
    previous_boundary: Option<BoundaryReason>,
    state: StreamState,
}

impl<R: SegmentRecognizer> StreamProcessor<R> {
    /// Create a new streaming processor after validating preview intervals.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::InvalidPreviewInterval`] if `preview_ms == 0` or
    /// `first_preview_ms == Some(0)`.
    pub fn new(config: StreamConfig, recognizer: R) -> Result<Self, StreamError> {
        if config.preview_ms == 0 || config.first_preview_ms == Some(0) {
            return Err(StreamError::InvalidPreviewInterval);
        }
        let step = ms_to_samples(config.preview_ms).max(1);
        let next_interval = config
            .first_preview_ms
            .map_or(step, |ms| ms_to_samples(ms).max(1));
        Ok(Self {
            segmenter: config.segmenter,
            recognizer,
            step,
            next_interval,
            quiet_tail: ms_to_samples(config.quiet_tail_ms),
            pending: Vec::with_capacity(FRAME_BYTES * 2),
            last_end: None,
            last_text: String::new(),
            previous_boundary: None,
            state: StreamState::Active,
        })
    }

    /// Access the wrapped recognizer.
    #[must_use]
    pub const fn recognizer(&self) -> &R {
        &self.recognizer
    }

    /// Mutably access the wrapped recognizer.
    pub fn recognizer_mut(&mut self) -> &mut R {
        &mut self.recognizer
    }

    fn reset_buffers(&mut self) {
        self.pending.clear();
        self.segmenter.reset();
        self.last_end = None;
        self.last_text.clear();
    }

    /// Discard all pending audio and prevent any further previews or commits.
    pub fn cancel(&mut self) {
        if self.state != StreamState::Errored {
            self.state = StreamState::Cancelled;
        }
        self.reset_buffers();
    }

    fn mark_errored(&mut self) {
        self.state = StreamState::Errored;
        self.reset_buffers();
    }

    fn recognize_preview(&mut self) -> Result<Option<String>, StreamError> {
        if !self.segmenter.nonzero() {
            return Ok(Some(String::new()));
        }
        if self.last_end == Some(self.segmenter.end()) {
            return Ok(Some(self.last_text.clone()));
        }
        let decoded = self.recognizer.decode(self.segmenter.buffer(), false)?;
        if !decoded.valid {
            return Ok(None);
        }
        Ok(Some(decoded.text))
    }

    fn preview_due(&self) -> bool {
        let anchor = self.last_end.unwrap_or(self.segmenter.start());
        self.segmenter.end().saturating_sub(anchor) >= self.next_interval
    }

    fn commit_segment(&mut self, reason: BoundaryReason) -> Result<Update, StreamError> {
        let start = self.segmenter.start();
        let end = self.segmenter.end();
        let length = end.saturating_sub(start);
        if !self.segmenter.nonzero() {
            return Ok(Update::commit(
                start,
                end,
                String::new(),
                Some(reason),
                SegmentStatus::Normal,
            ));
        }
        if reason == BoundaryReason::Release
            && self.previous_boundary == Some(BoundaryReason::Pause)
            && length <= self.quiet_tail
            && self.segmenter.quiet() == length
        {
            return Ok(Update::commit(
                start,
                end,
                String::new(),
                Some(reason),
                SegmentStatus::QuietTail,
            ));
        }
        let result = self.recognizer.decode(self.segmenter.buffer(), true)?;
        let kind = if result.valid {
            UpdateKind::Commit
        } else {
            UpdateKind::Review
        };
        Ok(Update {
            kind,
            start,
            end,
            text: result.text,
            reason: Some(reason),
            status: result.status,
        })
    }

    fn commit_boundary(
        &mut self,
        boundary: BoundaryReason,
        emit: &mut impl FnMut(Update),
    ) -> Result<(), StreamError> {
        let update = match self.commit_segment(boundary) {
            Ok(update) => update,
            Err(err) => {
                self.mark_errored();
                return Err(err);
            }
        };
        emit(update);
        self.previous_boundary = Some(boundary);
        self.segmenter.reset();
        self.last_end = None;
        self.last_text.clear();
        Ok(())
    }

    /// Ingest one capture packet of at most [`FRAME_BYTES`] bytes.
    ///
    /// Pass `backlog_empty = true` when no additional packets are queued behind
    /// this one (enabling preview generation when cadence is reached), or
    /// `false` to suppress previews while catching up on buffered audio.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::Terminated`] if a prior call failed,
    /// [`StreamError::PacketTooLarge`] if `packet.len() > FRAME_BYTES`, or
    /// propagates recognizer/frame errors. Every error permanently terminates
    /// this processor.
    pub fn push_packet(
        &mut self,
        packet: &[u8],
        backlog_empty: bool,
        observe_audio: Option<&mut AudioObserver<'_>>,
        mut emit: impl FnMut(Update),
    ) -> Result<(), StreamError> {
        match self.state {
            StreamState::Active => {}
            StreamState::Closed | StreamState::Cancelled => return Ok(()),
            StreamState::Errored => return Err(StreamError::Terminated),
        }
        if packet.len() > FRAME_BYTES {
            self.mark_errored();
            return Err(StreamError::PacketTooLarge {
                len: packet.len(),
                max: FRAME_BYTES,
            });
        }
        if packet.is_empty() {
            return Ok(());
        }
        let reason = if self.pending.is_empty() && packet.len() == FRAME_BYTES {
            let reason = match self.segmenter.append(packet) {
                Ok(reason) => reason,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            if let Some(observer) = observe_audio {
                observer(packet, false);
            }
            reason
        } else {
            self.pending.extend_from_slice(packet);
            if self.pending.len() < FRAME_BYTES {
                return Ok(());
            }
            let reason = match self.segmenter.append(&self.pending[..FRAME_BYTES]) {
                Ok(reason) => reason,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            if let Some(observer) = observe_audio {
                observer(&self.pending[..FRAME_BYTES], false);
            }
            self.pending.drain(..FRAME_BYTES);
            reason
        };
        if let Some(boundary) = reason {
            self.commit_boundary(boundary, &mut emit)?;
        } else if backlog_empty && self.preview_due() {
            self.next_interval = self.step;
            let preview = match self.recognize_preview() {
                Ok(preview) => preview,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            let end = self.segmenter.end();
            self.last_end = Some(end);
            if let Some(text) = preview {
                self.last_text = text.clone();
                emit(Update::preview(self.segmenter.start(), end, text));
            }
        }
        Ok(())
    }

    /// Finish the stream, flushing any final partial frame, invoking the audio
    /// observer with `(&[], true)`, committing any remaining audio as `release`,
    /// and emitting `end`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::Terminated`] if a prior call failed,
    /// [`StreamError::UnpairedTrailingByte`] if an odd byte remains at EOF,
    /// or propagates recognizer/frame errors. Every error permanently
    /// terminates this processor.
    pub fn finish(
        &mut self,
        mut observe_audio: Option<&mut AudioObserver<'_>>,
        mut emit: impl FnMut(Update),
    ) -> Result<(), StreamError> {
        match self.state {
            StreamState::Active => {}
            StreamState::Closed | StreamState::Cancelled => return Ok(()),
            StreamState::Errored => return Err(StreamError::Terminated),
        }
        if !self.pending.len().is_multiple_of(2) {
            self.mark_errored();
            return Err(StreamError::UnpairedTrailingByte);
        }
        self.state = StreamState::Closed;
        if !self.pending.is_empty() {
            let size = self.pending.len().min(FRAME_BYTES);
            let frame: Vec<u8> = self.pending.drain(..size).collect();
            let reason = match self.segmenter.append(&frame) {
                Ok(reason) => reason,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            if let Some(observer) = observe_audio.as_deref_mut() {
                observer(&frame, false);
            }
            if let Some(boundary) = reason {
                self.commit_boundary(boundary, &mut emit)?;
            }
        }
        if let Some(observer) = observe_audio {
            observer(&[], true);
        }
        if !self.segmenter.buffer().is_empty() {
            let update = match self.commit_segment(BoundaryReason::Release) {
                Ok(update) => update,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            emit(update);
        }
        emit(Update::end(self.segmenter.end()));
        Ok(())
    }
}

/// Drive [`StreamProcessor`] synchronously over recorded capture packets.
///
/// Every packet is checked against [`FRAME_BYTES`], an error discards the
/// remaining audio without flushing the observer or committing, and each
/// item supplies its own `backlog_empty` flag.
///
/// # Errors
///
/// Returns the first capture, framing, or decode error encountered.
pub fn stream_packets<I, R>(
    packets: I,
    config: StreamConfig,
    recognizer: R,
    mut observe_audio: Option<&mut AudioObserver<'_>>,
) -> Result<Vec<Update>, StreamError>
where
    I: IntoIterator<Item = Result<(Vec<u8>, bool), StreamError>>,
    R: SegmentRecognizer,
{
    let mut processor = StreamProcessor::new(config, recognizer)?;
    let mut updates = Vec::new();
    for item in packets {
        match item {
            Ok((packet, backlog_empty)) => {
                processor.push_packet(
                    &packet,
                    backlog_empty,
                    observe_audio.as_deref_mut(),
                    |update| updates.push(update),
                )?;
            }
            Err(err) => {
                processor.cancel();
                return Err(err);
            }
        }
    }
    processor.finish(observe_audio, |update| updates.push(update))?;
    Ok(updates)
}
