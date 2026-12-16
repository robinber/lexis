//! Incremental streaming driver and synchronous packet adapter.

use super::{
    BoundaryReason, DEFAULT_FIRST_PREVIEW_MS, DEFAULT_PREVIEW_MS, FRAME_BYTES, QUIET_TAIL_SAMPLES,
    SegmentRecognizer, SegmentStatus, Segmenter, StreamError, Update, UpdateKind,
    segmenter::ms_to_samples,
};

/// Callback observing each reassembled PCM16 frame (`flush = false`) and a
/// single flush call (`&[], true`) immediately before the `release` commit.
pub type AudioObserver<'a> = dyn FnMut(&[u8], bool) + 'a;

/// Configuration for [`StreamProcessor`].
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Segmenter governing pause/limit boundaries.
    pub segmenter: Segmenter,
    /// Steady-state preview cadence in milliseconds (`480` default).
    pub preview_ms: u32,
    /// Optional first-preview cadence in milliseconds (falls back to `preview_ms` when `None`).
    pub first_preview_ms: Option<u32>,
    /// When `true` (default), commits invoke `decode(..., final=true)`
    /// and may emit `review` on invalid results. When `false` (matching `stream(..., checked_decode=None)`),
    /// commits reuse identical-end preview text and always emit `commit` / `normal`.
    pub checked_commits: bool,
}

impl StreamConfig {
    /// Construct a default streaming configuration for a given [`Segmenter`].
    #[must_use]
    pub const fn new(segmenter: Segmenter) -> Self {
        Self {
            segmenter,
            preview_ms: DEFAULT_PREVIEW_MS,
            first_preview_ms: Some(DEFAULT_FIRST_PREVIEW_MS),
            checked_commits: true,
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
/// Reassembles arbitrarily split capture packets (`<= 640` bytes each) into
/// 20 ms PCM16 frames, enforces preview cadence and backlog suppression,
/// optimizes digital silence and `quiet_tail` residues, and drives an optional
/// audio observer callback.
pub struct StreamProcessor<R: SegmentRecognizer> {
    segmenter: Segmenter,
    recognizer: R,
    step: usize,
    next_interval: usize,
    checked_commits: bool,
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
            checked_commits: config.checked_commits,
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

    fn recognize_preview(&mut self) -> Result<String, StreamError> {
        if !self.segmenter.nonzero() {
            return Ok(String::new());
        }
        if self.last_end == Some(self.segmenter.end()) {
            return Ok(self.last_text.clone());
        }
        let decoded = self.recognizer.decode(self.segmenter.buffer(), false)?;
        Ok(decoded.text)
    }

    fn preview_due(&self) -> bool {
        let anchor = self.last_end.unwrap_or(self.segmenter.start());
        self.segmenter.end().saturating_sub(anchor) >= self.next_interval
    }

    fn commit_segment(&mut self, reason: BoundaryReason) -> Result<Update, StreamError> {
        let start = self.segmenter.start();
        let end = self.segmenter.end();
        let length = end.saturating_sub(start);
        if reason == BoundaryReason::Release
            && self.previous_boundary == Some(BoundaryReason::Pause)
            && length <= QUIET_TAIL_SAMPLES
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
        if !self.checked_commits || !self.segmenter.nonzero() {
            let text = self.recognize_preview()?;
            return Ok(Update::commit(
                start,
                end,
                text,
                Some(reason),
                SegmentStatus::Normal,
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
        } else if backlog_empty && self.preview_due() {
            self.next_interval = self.step;
            let text = match self.recognize_preview() {
                Ok(text) => text,
                Err(err) => {
                    self.mark_errored();
                    return Err(err);
                }
            };
            let end = self.segmenter.end();
            self.last_text = text.clone();
            self.last_end = Some(end);
            emit(Update::preview(self.segmenter.start(), end, text));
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

/// Drive [`StreamProcessor`] synchronously over an iterator of capture packets.
///
/// Run the stream processor on deterministic in-memory inputs:
/// every packet is checked against [`FRAME_BYTES`], errors discard remaining
/// audio without invoking `observe_audio(_, true)` or committing, and
/// `backlog_empty` is passed through from each `(packet, backlog_empty)` item.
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
