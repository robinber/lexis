//! Dictation session state machine coordinating segmentation, ASR, and proofreading.

use std::{borrow::Cow, collections::BTreeMap, error::Error, fmt, sync::Arc};

use lexis_protocol::MAX_SERVER_EVENT_BYTES;

use crate::{
    config::{Config, Preview},
    diagnostics::{EndTrace, Timings, Tracer, round_tenths},
    language::{JoinPolicy, LanguagePack},
    prompts::{
        ContextTooLong, PromptError, TranscriptionMode, WritingProfile, is_valid_dictionary,
        with_profile,
    },
    replacements::{Replacement, ReplacementError, Replacements},
    streaming::{
        AudioObserver, FRAME_BYTES, SegmentRecognizer, SegmentStatus, StreamConfig, StreamError,
        StreamProcessor, Update, UpdateKind,
    },
};

use super::{
    Clock, CorrectionStatus, CorrectionWindow, ProofreadBackend, ProofreadCounters, Proofreader,
};

/// Request parameters opening a single dictation session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    /// Client-assigned session identifier.
    pub id: String,
    /// Active writing profile.
    pub profile: WritingProfile,
    /// Transcription mode (`clean` vs `verbatim`).
    pub mode: TranscriptionMode,
    /// Whether proofreading is requested for this session.
    pub correction: bool,
    /// Caller-supplied session dictionary terms.
    pub dictionary: Vec<String>,
    /// Caller-supplied pairs rewriting heard forms in recognized text.
    pub replacements: Vec<Replacement>,
    /// Interval between previews, in milliseconds.
    pub preview_ms: u32,
    /// Delay before the first preview of a dictation, or `preview_ms` when `None`.
    pub first_preview_ms: Option<u32>,
}

impl SessionConfig {
    /// A session with the default profile, mode and preview cadence, an empty
    /// dictionary and no correction.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        let preview = Preview::default();
        Self {
            id: id.into(),
            profile: WritingProfile::default(),
            mode: TranscriptionMode::default(),
            correction: false,
            dictionary: Vec::new(),
            replacements: Vec::new(),
            preview_ms: preview.interval_ms,
            first_preview_ms: Some(preview.first_ms),
        }
    }

    fn prepare(self) -> Result<PreparedSession, SessionError> {
        if !is_valid_dictionary(&self.dictionary) {
            return Err(SessionError::InvalidVocabulary);
        }
        let replacements =
            Replacements::new(&self.replacements).map_err(SessionError::InvalidReplacements)?;
        Ok(PreparedSession {
            id: self.id,
            profile: self.profile,
            mode: self.mode,
            correction: self.correction,
            dictionary: self.dictionary,
            replacements: Arc::new(replacements),
            preview_ms: Some(self.preview_ms),
            first_preview_ms: Some(self.first_preview_ms.unwrap_or(self.preview_ms)),
        })
    }
}

/// Session input after dictionary validation and replacement compilation.
/// Only wire requests can leave intervals for the server to fill in.
pub(crate) struct PreparedSession {
    pub id: String,
    pub profile: WritingProfile,
    pub mode: TranscriptionMode,
    pub correction: bool,
    pub dictionary: Vec<String>,
    pub replacements: Arc<Replacements>,
    pub preview_ms: Option<u32>,
    pub first_preview_ms: Option<u32>,
}

impl PreparedSession {
    pub(crate) fn preview(&self, defaults: Preview) -> Preview {
        Preview {
            first_ms: self.first_preview_ms.unwrap_or(defaults.first_ms),
            interval_ms: self.preview_ms.unwrap_or(defaults.interval_ms),
        }
    }
}

/// Events emitted by [`DictationSession`] on the WebSocket protocol.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionEvent {
    /// Session opened and decoder initialized.
    Opened {
        /// Session identifier.
        id: String,
        /// Count of caller-supplied dictionary terms.
        dictionary_size: usize,
        /// Count of profile terms added to the session dictionary.
        profile_terms_added: usize,
        /// Count of caller-supplied replacement pairs.
        replacement_count: usize,
        /// Active transcription mode.
        mode: TranscriptionMode,
        /// Whether proofreading was requested.
        correction: bool,
        /// Whether proofreading backend is ready for this session.
        correction_ready: bool,
    },
    /// Streaming preview, commit, or review event.
    Update {
        /// Session identifier.
        id: String,
        /// Underlying streaming update.
        update: Update,
    },
    /// Assembled raw transcript emitted before starting the post-`raw` deadline.
    Raw {
        /// Session identifier.
        id: String,
        /// Joined non-empty committed segments.
        text: String,
        /// Whether any segment required review.
        needs_review: bool,
    },
    /// Final transcript after optional proofreading.
    Final {
        /// Session identifier.
        id: String,
        /// Final text (raw on fallback/disabled).
        text: String,
        /// Final proofreading status.
        status: CorrectionStatus,
        /// Post-`raw` correction elapsed time rounded to 0.1 ms (`0.0` if disabled).
        correction_ms: f64,
        /// Count of early background proofreading jobs submitted.
        early_jobs: usize,
        /// Progressive counters, present only when progressive proofreading ran.
        progressive: Option<ProofreadCounters>,
    },
    /// Normal terminal event at the end of a finished session.
    End {
        /// Session identifier.
        id: String,
        /// End sample coordinate.
        start: usize,
        /// End sample coordinate.
        end: usize,
    },
    /// Terminal event emitted when a session is cancelled before or after `finish`.
    EndCancelled {
        /// Session identifier.
        id: String,
    },
}

/// Errors opening or running a [`DictationSession`].
#[derive(Debug)]
#[non_exhaustive]
pub enum SessionError {
    /// Session dictionary is too long or holds an invalid term.
    InvalidVocabulary,
    /// Replacement pairs were rejected.
    InvalidReplacements(ReplacementError),
    /// The expanded text alone exceeds the server event budget.
    TranscriptTooLong,
    /// Preview cadence was zero.
    InvalidPreviewInterval,
    /// Correction was requested when no proofreader backend is loaded.
    CorrectionNotLoaded,
    /// Decoder context exceeded available positions even without profile additions.
    ContextTooLong(ContextTooLong),
    /// Prompt or profile error.
    Prompt(PromptError),
    /// Streaming, framing, or recognizer error.
    Stream(StreamError),
    /// Session was already terminated by a prior error and cannot be reused.
    Terminated,
    /// Spawning the background proofreading thread failed.
    ThreadSpawn(String),
    /// Background proofreading worker thread panicked.
    WorkerPanicked,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVocabulary => f.write_str("invalid session vocabulary"),
            Self::InvalidReplacements(err) => write!(f, "invalid session replacements: {err}"),
            Self::TranscriptTooLong => f.write_str("transcript too long"),
            Self::InvalidPreviewInterval => f.write_str("preview intervals must be positive"),
            Self::CorrectionNotLoaded => {
                f.write_str("correction requested but no proofreader is loaded")
            }
            Self::ContextTooLong(err) => write!(f, "{err}"),
            Self::Prompt(err) => write!(f, "{err}"),
            Self::Stream(err) => write!(f, "{err}"),
            Self::Terminated => f.write_str("session already terminated after an error"),
            Self::ThreadSpawn(msg) => write!(f, "failed to spawn proofreader thread: {msg}"),
            Self::WorkerPanicked => f.write_str("proofreader worker thread panicked"),
        }
    }
}

impl Error for SessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ContextTooLong(err) => err.source(),
            Self::Prompt(err) => err.source(),
            Self::Stream(err) => err.source(),
            Self::InvalidReplacements(err) => Some(err),
            Self::InvalidVocabulary
            | Self::TranscriptTooLong
            | Self::InvalidPreviewInterval
            | Self::CorrectionNotLoaded
            | Self::Terminated
            | Self::ThreadSpawn(_)
            | Self::WorkerPanicked => None,
        }
    }
}

impl From<PromptError> for SessionError {
    fn from(value: PromptError) -> Self {
        match value {
            PromptError::ContextTooLong(err) => Self::ContextTooLong(err),
            other => Self::Prompt(other),
        }
    }
}

impl From<StreamError> for SessionError {
    fn from(value: StreamError) -> Self {
        Self::Stream(value)
    }
}

enum SessionRecognizer<R: SegmentRecognizer> {
    Direct(R),
    Timed(Timings<R>),
}

impl<R: SegmentRecognizer> SessionRecognizer<R> {
    fn observe(&mut self, event: &Update) {
        if let Self::Timed(timings) = self {
            timings.observe(event);
        }
    }
}

impl<R: SegmentRecognizer> SegmentRecognizer for SessionRecognizer<R> {
    fn decode(
        &mut self,
        pcm: &[u8],
        final_decode: bool,
    ) -> Result<crate::streaming::DecodedSegment, StreamError> {
        match self {
            Self::Direct(inner) => inner.decode(pcm, final_decode),
            Self::Timed(timings) => timings.decode(pcm, final_decode),
        }
    }
}

/// Everything a session borrows from the process that hosts it.
pub struct SessionResources<'a> {
    /// Writing resources of the dictated language, if any.
    pub pack: Option<Arc<LanguagePack>>,
    /// Terms added to the dictionary of each writing profile.
    pub profiles: &'a BTreeMap<WritingProfile, Vec<String>>,
    /// Proofreader for sessions that request correction.
    pub corrector: Option<Arc<dyn ProofreadBackend>>,
    /// Clock of the release deadline and of the reported correction time.
    pub clock: Arc<dyn Clock>,
    /// Destination of the content-free metrics.
    pub tracer: Arc<Tracer>,
    /// Segmentation, mode policies and the release duration.
    pub config: &'a Config,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionState {
    Active,
    Closed,
    Errored,
}

/// Coordinate the lifetime of a single dictation.
///
/// Owns all per-session state (segmenter, decoder, optional progressive
/// proofreader, shared deadline window, and committed transcript) so consecutive
/// sessions are completely isolated with zero leaked text or vocabulary.
pub struct DictationSession<R: SegmentRecognizer> {
    id: String,
    profile: WritingProfile,
    correction: bool,
    correction_ready: bool,
    terms: Vec<String>,
    replacements: Arc<Replacements>,
    stream: StreamProcessor<SessionRecognizer<R>>,
    window: Option<Arc<CorrectionWindow>>,
    pub(super) progressive: Option<Proofreader>,
    clock: Arc<dyn Clock>,
    tracer: Arc<Tracer>,
    committed: String,
    join: JoinPolicy,
    retries: usize,
    review: bool,
    state: SessionState,
}

impl<R: SegmentRecognizer> DictationSession<R> {
    /// Validate the request, add the profile terms its mode allows (falling
    /// back to the requested terms on [`SessionError::ContextTooLong`]),
    /// set up segmentation and optional progressive proofreading, and emit
    /// [`SessionEvent::Opened`].
    ///
    /// `make_decoder` receives the mode, the profile and the effective
    /// dictionary. It may be called a second time with fewer terms.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] on invalid request parameters, a missing
    /// proofreader, an unrecoverable [`ContextTooLong`] or a segmenter failure.
    pub fn open<F>(
        config: SessionConfig,
        resources: SessionResources<'_>,
        make_decoder: F,
        emit: impl FnMut(SessionEvent),
    ) -> Result<Self, SessionError>
    where
        F: FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
    {
        Self::open_prepared(config.prepare()?, resources, make_decoder, emit)
    }

    pub(crate) fn open_prepared<F>(
        config: PreparedSession,
        resources: SessionResources<'_>,
        mut make_decoder: F,
        mut emit: impl FnMut(SessionEvent),
    ) -> Result<Self, SessionError>
    where
        F: FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
    {
        let SessionResources {
            pack,
            profiles,
            corrector,
            clock,
            tracer,
            config: tuning,
        } = resources;
        let policy = tuning.mode(config.mode);
        let join = pack
            .as_deref()
            .map_or(JoinPolicy::Space, LanguagePack::join);
        let preview = config.preview(tuning.preview);
        let replacements = config.replacements;
        let caller_terms: Vec<String> = config
            .dictionary
            .iter()
            .map(|term| term.trim().to_owned())
            .collect();
        if preview.interval_ms == 0 || preview.first_ms == 0 {
            return Err(SessionError::InvalidPreviewInterval);
        }
        if config.correction && corrector.is_none() {
            return Err(SessionError::CorrectionNotLoaded);
        }

        let additions: &[String] = if policy.profile_terms {
            profiles.get(&config.profile).map_or(&[], Vec::as_slice)
        } else {
            &[]
        };
        let mut terms = with_profile(&caller_terms, additions)?;
        let decoder = match make_decoder(config.mode, config.profile, &terms) {
            Ok(dec) => dec,
            Err(SessionError::ContextTooLong(err)) => {
                if terms.len() == caller_terms.len() {
                    return Err(SessionError::ContextTooLong(err));
                }
                terms.clone_from(&caller_terms);
                make_decoder(config.mode, config.profile, &terms)?
            }
            Err(other) => return Err(other),
        };

        let recognizer = if tracer.enabled() {
            SessionRecognizer::Timed(Timings::new(decoder, &terms, Arc::clone(&tracer)))
        } else {
            SessionRecognizer::Direct(decoder)
        };

        let stream_cfg = StreamConfig {
            segmenter: tuning.segmenter(config.mode)?,
            preview_ms: preview.interval_ms,
            first_preview_ms: Some(preview.first_ms),
            quiet_tail_ms: tuning.segmentation.quiet_tail_ms,
        };
        let stream = StreamProcessor::new(stream_cfg, recognizer)?;

        let correction_ready = config.correction
            && corrector
                .as_ref()
                .is_some_and(|backend| backend.prepare_session());
        let window = if config.correction {
            corrector.map(|backend| {
                Arc::new(
                    CorrectionWindow::new(
                        backend,
                        Arc::clone(&clock),
                        Some(Arc::clone(&tracer)),
                        tuning.proofreading.release(),
                    )
                    .with_replacements(Arc::clone(&replacements)),
                )
            })
        } else {
            None
        };
        let progressive = match (&window, pack) {
            (Some(win), Some(pack))
                if correction_ready && policy.progressive && pack.progressive() =>
            {
                Some(Proofreader::new(
                    Arc::clone(win),
                    terms.clone(),
                    config.profile,
                    pack,
                )?)
            }
            _ => None,
        };

        emit(SessionEvent::Opened {
            id: config.id.clone(),
            dictionary_size: caller_terms.len(),
            profile_terms_added: terms.len().saturating_sub(caller_terms.len()),
            replacement_count: replacements.len(),
            mode: config.mode,
            correction: config.correction,
            correction_ready,
        });

        Ok(Self {
            id: config.id,
            profile: config.profile,
            correction: config.correction,
            correction_ready,
            terms,
            replacements,
            stream,
            window,
            progressive,
            clock,
            tracer,
            committed: String::new(),
            join,
            retries: 0,
            review: false,
            state: SessionState::Active,
        })
    }

    /// Access the shared [`CorrectionWindow`] if proofreading is enabled
    /// (e.g. to trigger cooperative abort from a watched-finish reader).
    #[must_use]
    pub fn window(&self) -> Option<Arc<CorrectionWindow>> {
        self.window.as_ref().map(Arc::clone)
    }

    /// Return the effective dictionary terms active in this session.
    #[must_use]
    pub fn effective_terms(&self) -> &[String] {
        &self.terms
    }

    fn handle_stream_update(
        &mut self,
        mut event: Update,
        emit: &mut impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        if matches!(event.kind, UpdateKind::Commit | UpdateKind::Review)
            && event.status == SegmentStatus::RetriedEmpty
        {
            self.retries += 1;
        }
        // Observe the pre-replacement ASR text so dictionary_hits reflects recognizer hits.
        self.stream.recognizer_mut().observe(&event);
        // A preview replaces its predecessor. Only a commit consumes space in
        // the accumulated raw transcript. The transport also checks JSON size.
        let mut remaining = MAX_SERVER_EVENT_BYTES;
        let separator = if self.committed.is_empty() {
            ""
        } else {
            self.join.separator()
        };
        if event.kind == UpdateKind::Commit && !event.text.is_empty() {
            remaining = remaining.saturating_sub(self.committed.len() + separator.len());
        }
        match self.replacements.try_apply(&event.text, |bytes| {
            remaining = remaining
                .checked_sub(bytes)
                .ok_or(SessionError::TranscriptTooLong)?;
            Ok(())
        }) {
            Ok(Cow::Owned(text)) => event.text = text,
            Ok(Cow::Borrowed(_)) => {}
            Err(error) => {
                self.fail_internal();
                return Err(error);
            }
        }
        if let Some(progressive) = self.progressive.as_mut() {
            progressive.observe(&event);
        }
        match event.kind {
            UpdateKind::Commit => {
                if !event.text.is_empty() {
                    self.committed.push_str(separator);
                    self.committed.push_str(&event.text);
                }
                emit(SessionEvent::Update {
                    id: self.id.clone(),
                    update: event,
                });
                Ok(())
            }
            UpdateKind::Review => {
                self.review = true;
                emit(SessionEvent::Update {
                    id: self.id.clone(),
                    update: event,
                });
                Ok(())
            }
            UpdateKind::Preview => {
                emit(SessionEvent::Update {
                    id: self.id.clone(),
                    update: event,
                });
                Ok(())
            }
            UpdateKind::End => self.finalize_on_end(event, emit),
        }
    }

    fn finalize_on_end(
        &mut self,
        event: Update,
        emit: &mut impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        if self.window.as_ref().is_some_and(|w| w.is_cancelled()) {
            return self.abort_checked(emit);
        }
        let raw = std::mem::take(&mut self.committed);
        emit(SessionEvent::Raw {
            id: self.id.clone(),
            text: raw.clone(),
            needs_review: self.review,
        });
        if let Some(window) = &self.window {
            window.release();
        }
        let start = self.clock.now();
        let (text, status) =
            if self.correction && !self.correction_ready && !raw.is_empty() && !self.review {
                (raw.clone(), CorrectionStatus::Unavailable)
            } else if self.review {
                (raw.clone(), CorrectionStatus::NeedsReview)
            } else if raw.is_empty() {
                (raw.clone(), CorrectionStatus::Silence)
            } else if let Some(progressive) = self.progressive.as_mut() {
                progressive.apply(&raw)
            } else if let Some(window) = &self.window {
                window.apply(&raw, &self.terms, self.profile)
            } else {
                (raw.clone(), CorrectionStatus::Disabled)
            };
        // A correction that rewrites a written form loses the whole proofread.
        let (text, status) = if text != raw && !self.replacements.preserved(&raw, &text) {
            (raw.clone(), CorrectionStatus::ProtectedValue)
        } else {
            (text, status)
        };

        if self.window.as_ref().is_some_and(|w| w.is_cancelled()) {
            return self.abort_checked(emit);
        }

        // Validation and assembly also consume the shared release budget.
        let finished = self.clock.now();
        let (text, status) = if status == CorrectionStatus::Ok
            && self
                .window
                .as_ref()
                .and_then(|w| w.deadline())
                .is_some_and(|limit| finished >= limit)
        {
            (raw, CorrectionStatus::Incomplete)
        } else {
            (text, status)
        };
        let correction_ms = if self.correction {
            round_tenths(finished.saturating_sub(start).as_secs_f64() * 1000.0)
        } else {
            0.0
        };
        let counters = self
            .progressive
            .as_ref()
            .map(|progressive| progressive.counters(status));
        let early_jobs = counters.map_or(0, |counters| counters.early_jobs);

        // Join background workers BEFORE publishing Final/end so a panicked
        // superseded draft job cannot leak a spurious Final(Ok) event.
        let cleanup_start = self.tracer.enabled().then(|| self.tracer.now_monotonic());
        let cleanup = self.cleanup_workers();
        let cleanup_elapsed =
            cleanup_start.map(|start| self.tracer.now_monotonic().saturating_sub(start));
        if let Err(err) = cleanup {
            self.fail_internal();
            return Err(err);
        }
        self.state = SessionState::Closed;

        emit(SessionEvent::Final {
            id: self.id.clone(),
            text,
            status,
            correction_ms,
            early_jobs,
            progressive: counters,
        });

        self.tracer.log_end_with_cleanup(
            &EndTrace {
                review: self.review,
                status: status.as_str(),
                correction_ms,
                retries: self.retries,
                early_jobs,
                progressive: counters,
            },
            cleanup_elapsed,
        );

        emit(SessionEvent::End {
            id: self.id.clone(),
            start: event.start,
            end: event.end,
        });
        Ok(())
    }

    fn cleanup_workers(&mut self) -> Result<(), SessionError> {
        if let Some(window) = &self.window {
            window.cancel();
        }
        if let Some(mut progressive) = self.progressive.take() {
            progressive.close()?;
        }
        Ok(())
    }

    fn discard_corrections(&mut self) -> Result<(), SessionError> {
        let cleanup = self.cleanup_workers();
        if let Some(window) = &self.window {
            window.forget();
        }
        cleanup
    }

    fn fail_internal(&mut self) {
        self.state = SessionState::Errored;
        self.stream.cancel();
        self.committed.clear();
        let _ = self.discard_corrections();
    }

    fn abort_checked(&mut self, emit: &mut impl FnMut(SessionEvent)) -> Result<(), SessionError> {
        match self.state {
            SessionState::Active => {}
            SessionState::Closed => return Ok(()),
            SessionState::Errored => return Err(SessionError::Terminated),
        }
        self.state = SessionState::Closed;
        self.stream.cancel();
        let cleanup = self.discard_corrections();
        self.committed.clear();
        if let Err(err) = cleanup {
            self.state = SessionState::Errored;
            return Err(err);
        }
        self.tracer.log_cancel();
        emit(SessionEvent::EndCancelled {
            id: self.id.clone(),
        });
        Ok(())
    }

    /// Push one capture packet of at most [`FRAME_BYTES`] bytes into the session.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Terminated`] if a prior call failed, or
    /// [`SessionError::Stream`] on oversized packet or recognizer failure.
    /// Any error cancels and joins background workers and permanently
    /// terminates this session before returning. An oversized expansion
    /// returns [`SessionError::TranscriptTooLong`].
    pub fn push_packet(
        &mut self,
        packet: &[u8],
        backlog_empty: bool,
        observe_audio: Option<&mut AudioObserver<'_>>,
        mut emit: impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        match self.state {
            SessionState::Active => {}
            SessionState::Closed => return Ok(()),
            SessionState::Errored => return Err(SessionError::Terminated),
        }
        let mut updates = Vec::new();
        if let Err(err) = self
            .stream
            .push_packet(packet, backlog_empty, observe_audio, |u| updates.push(u))
        {
            self.fail_internal();
            return Err(SessionError::Stream(err));
        }
        for update in updates {
            self.handle_stream_update(update, &mut emit)?;
        }
        Ok(())
    }

    /// Push an arbitrary-length PCM16 chunk, slicing it into [`FRAME_BYTES`]
    /// packets.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Terminated`] if a prior call failed, or
    /// [`SessionError::Stream`] on recognizer failure, or
    /// [`SessionError::TranscriptTooLong`] for an oversized expansion.
    pub fn push_audio_chunk(
        &mut self,
        pcm: &[u8],
        backlog_empty_at_end: bool,
        mut observe_audio: Option<&mut AudioObserver<'_>>,
        mut emit: impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        match self.state {
            SessionState::Active => {
                if pcm.is_empty() {
                    return Ok(());
                }
            }
            SessionState::Closed => return Ok(()),
            SessionState::Errored => return Err(SessionError::Terminated),
        }
        let mut chunks = pcm.chunks(FRAME_BYTES).peekable();
        while let Some(chunk) = chunks.next() {
            let is_last = chunks.peek().is_none();
            let empty_after = is_last && backlog_empty_at_end;
            self.push_packet(chunk, empty_after, observe_audio.as_deref_mut(), &mut emit)?;
        }
        Ok(())
    }

    /// Finish audio capture, flush remaining PCM, emit `Raw`, start the release
    /// deadline, proofread, and emit `Final` + `End` (or `EndCancelled` if aborted).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Terminated`] if a prior call failed,
    /// [`SessionError::WorkerPanicked`] if the background proofreader panicked,
    /// [`SessionError::TranscriptTooLong`] for an oversized expansion,
    /// or [`SessionError::Stream`] on unpaired trailing byte or recognizer failure.
    pub fn finish(
        &mut self,
        observe_audio: Option<&mut AudioObserver<'_>>,
        mut emit: impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        match self.state {
            SessionState::Active => {}
            SessionState::Closed => return Ok(()),
            SessionState::Errored => return Err(SessionError::Terminated),
        }
        let mut updates = Vec::new();
        if let Err(err) = self.stream.finish(observe_audio, |u| updates.push(u)) {
            self.fail_internal();
            return Err(SessionError::Stream(err));
        }
        for update in updates {
            self.handle_stream_update(update, &mut emit)?;
        }
        Ok(())
    }

    /// Cancel the active session immediately, discarding queued audio and stopping
    /// any active proofreading work before emitting [`SessionEvent::EndCancelled`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Terminated`] if a prior call failed, or
    /// [`SessionError::WorkerPanicked`] if the background proofreader panicked
    /// (in which case [`SessionEvent::EndCancelled`] is not emitted and the
    /// session is permanently terminated).
    pub fn cancel(&mut self, mut emit: impl FnMut(SessionEvent)) -> Result<(), SessionError> {
        self.abort_checked(&mut emit)
    }
}

impl<R: SegmentRecognizer> Drop for DictationSession<R> {
    fn drop(&mut self) {
        self.stream.cancel();
        let _ = if self.state == SessionState::Active {
            self.discard_corrections()
        } else {
            self.cleanup_workers()
        };
    }
}
