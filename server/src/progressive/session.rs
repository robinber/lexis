//! Dictation session state machine coordinating segmentation, ASR, and proofreading.

use std::{collections::BTreeMap, error::Error, fmt, sync::Arc};

use crate::{
    diagnostics::{EndTrace, ProgressiveCountersTrace, Timings, Tracer, round_tenths},
    language::{self, JoinPolicy, LanguagePack},
    literals::py_strip,
    prompts::{
        ContextTooLong, MAX_DICTIONARY_TERMS, PromptError, TranscriptionMode, WritingProfile,
        with_profile,
    },
    streaming::{
        AudioObserver, FRAME_BYTES, SegmentRecognizer, Segmenter, StreamConfig, StreamError,
        StreamProcessor, Update, UpdateKind,
    },
};

use super::{Clock, CorrectionStatus, CorrectionWindow, ProofreadBackend, Proofreader};

/// Request parameters opening a single dictation session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    /// Client-assigned session identifier.
    pub id: String,
    /// Active writing profile (`codex` default).
    pub profile: WritingProfile,
    /// Transcription mode (`clean` vs `verbatim`).
    pub mode: TranscriptionMode,
    /// Whether proofreading is requested for this session.
    pub correction: bool,
    /// Caller-supplied session dictionary terms.
    pub dictionary: Vec<String>,
    /// Steady-state preview cadence in milliseconds (`480` default).
    pub preview_ms: u32,
    /// First preview delay in milliseconds. Explicit `None` uses the steady cadence.
    pub first_preview_ms: Option<u32>,
}

impl SessionConfig {
    /// Construct a default `clean` + `codex` session config with the given ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            profile: WritingProfile::Codex,
            mode: TranscriptionMode::Clean,
            correction: false,
            dictionary: Vec::new(),
            preview_ms: crate::streaming::DEFAULT_PREVIEW_MS,
            first_preview_ms: Some(crate::streaming::DEFAULT_FIRST_PREVIEW_MS),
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
        /// Count of additional profile terms merged for `clean` mode.
        profile_terms_added: usize,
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
        /// Progressive counters (present only when progressive proofreading ran).
        progressive: Option<ProgressiveCountersTrace>,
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
    /// Session dictionary exceeded 512 terms or contained an empty entry.
    InvalidVocabulary,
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
            Self::InvalidPreviewInterval => f.write_str("preview intervals must be positive"),
            Self::CorrectionNotLoaded => f.write_str("correction requested but Qwen is not loaded"),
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
            Self::InvalidVocabulary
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

    fn retries(&self) -> usize {
        match self {
            Self::Direct(_) => 0,
            Self::Timed(timings) => timings.retries(),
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

pub(crate) struct SessionResources<'a> {
    pub(crate) pack: Option<Arc<LanguagePack>>,
    pub(crate) profiles: &'a BTreeMap<WritingProfile, Vec<String>>,
    pub(crate) corrector: Option<Arc<dyn ProofreadBackend>>,
    pub(crate) clock: Arc<dyn Clock>,
    pub(crate) tracer: Arc<Tracer>,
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
    stream: StreamProcessor<SessionRecognizer<R>>,
    window: Option<Arc<CorrectionWindow>>,
    pub(super) progressive: Option<Proofreader>,
    clock: Arc<dyn Clock>,
    tracer: Arc<Tracer>,
    committed: Vec<String>,
    join: JoinPolicy,
    review: bool,
    state: SessionState,
}

impl<R: SegmentRecognizer> DictationSession<R> {
    /// Validate request inputs, expand profile terms in `clean` mode (with
    /// automatic fallback to requested terms on [`SessionError::ContextTooLong`]),
    /// initialize segmentation and optional progressive proofreading, and emit
    /// [`SessionEvent::Opened`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] on invalid request parameters, missing
    /// corrector, unrecoverable [`ContextTooLong`], or segmenter failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit dependency injection of decoder, corrector, readiness probe, segmenter, clock, and tracer keeps the session state machine deterministic and I/O-free"
    )]
    pub fn open<F, S>(
        config: SessionConfig,
        profiles: &BTreeMap<WritingProfile, Vec<String>>,
        make_decoder: F,
        corrector: Option<Arc<dyn ProofreadBackend>>,
        prepare_correction: Option<&mut dyn FnMut() -> bool>,
        make_segmenter: Option<S>,
        clock: Arc<dyn Clock>,
        tracer: Arc<Tracer>,
        emit: impl FnMut(SessionEvent),
    ) -> Result<Self, SessionError>
    where
        F: FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
        S: FnOnce(u32) -> Result<Segmenter, StreamError>,
    {
        Self::open_with(
            config,
            SessionResources {
                pack: Some(language::french_shared().map_err(PromptError::from)?),
                profiles,
                corrector,
                clock,
                tracer,
            },
            make_decoder,
            prepare_correction,
            make_segmenter,
            emit,
        )
    }

    pub(crate) fn open_with<F, S>(
        config: SessionConfig,
        resources: SessionResources<'_>,
        mut make_decoder: F,
        prepare_correction: Option<&mut dyn FnMut() -> bool>,
        make_segmenter: Option<S>,
        mut emit: impl FnMut(SessionEvent),
    ) -> Result<Self, SessionError>
    where
        F: FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
        S: FnOnce(u32) -> Result<Segmenter, StreamError>,
    {
        let SessionResources {
            pack,
            profiles,
            corrector,
            clock,
            tracer,
        } = resources;
        let join = pack
            .as_deref()
            .map_or(JoinPolicy::Space, LanguagePack::join);
        if config.dictionary.len() > MAX_DICTIONARY_TERMS
            || config.dictionary.iter().any(|t| py_strip(t).is_empty())
        {
            return Err(SessionError::InvalidVocabulary);
        }
        if config.preview_ms == 0 || config.first_preview_ms == Some(0) {
            return Err(SessionError::InvalidPreviewInterval);
        }
        if config.correction && corrector.is_none() {
            return Err(SessionError::CorrectionNotLoaded);
        }

        let additions: &[String] = if config.mode == TranscriptionMode::Clean {
            profiles.get(&config.profile).map_or(&[], Vec::as_slice)
        } else {
            &[]
        };
        let mut terms = with_profile(&config.dictionary, additions)?;
        let decoder = match make_decoder(config.mode, config.profile, &terms) {
            Ok(dec) => dec,
            Err(SessionError::ContextTooLong(err)) => {
                if terms.len() == config.dictionary.len() {
                    return Err(SessionError::ContextTooLong(err));
                }
                terms.clone_from(&config.dictionary);
                make_decoder(config.mode, config.profile, &terms)?
            }
            Err(other) => return Err(other),
        };

        let recognizer = if tracer.enabled() {
            SessionRecognizer::Timed(Timings::new(decoder, &terms, Arc::clone(&tracer)))
        } else {
            SessionRecognizer::Direct(decoder)
        };

        let quiet_ms = match config.mode {
            TranscriptionMode::Clean => crate::streaming::CLEAN_QUIET_MS,
            TranscriptionMode::Verbatim => crate::streaming::VERBATIM_QUIET_MS,
        };
        let segmenter = match make_segmenter {
            Some(factory) => factory(quiet_ms)?,
            None => Segmenter::for_mode(config.mode)?,
        };

        let stream_cfg = StreamConfig {
            segmenter,
            preview_ms: config.preview_ms,
            first_preview_ms: Some(config.first_preview_ms.unwrap_or(config.preview_ms)),
            checked_commits: true,
        };
        let stream = StreamProcessor::new(stream_cfg, recognizer)?;

        let correction_ready = config.correction
            && prepare_correction.is_none_or(|probe| probe())
            && corrector
                .as_ref()
                .is_some_and(|backend| backend.prepare_session());
        let window = if config.correction {
            corrector.map(|backend| {
                Arc::new(CorrectionWindow::new(
                    backend,
                    Arc::clone(&clock),
                    Some(Arc::clone(&tracer)),
                ))
            })
        } else {
            None
        };
        let progressive = match (&window, pack) {
            (Some(win), Some(pack))
                if correction_ready
                    && config.mode == TranscriptionMode::Clean
                    && pack.progressive() =>
            {
                Some(Proofreader::with_pack(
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
            dictionary_size: config.dictionary.len(),
            profile_terms_added: terms.len().saturating_sub(config.dictionary.len()),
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
            stream,
            window,
            progressive,
            clock,
            tracer,
            committed: Vec::new(),
            join,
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
        event: Update,
        emit: &mut impl FnMut(SessionEvent),
    ) -> Result<(), SessionError> {
        self.stream.recognizer_mut().observe(&event);
        if let Some(progressive) = self.progressive.as_mut() {
            progressive.observe(&event);
        }
        match event.kind {
            UpdateKind::Commit => {
                if !event.text.is_empty() {
                    self.committed.push(event.text.clone());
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
        let raw = self.committed.join(self.join.separator());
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
                progressive.apply(&raw, &self.terms, self.profile)
            } else if let Some(window) = &self.window {
                window.apply(&raw, &self.terms, self.profile)
            } else {
                (raw.clone(), CorrectionStatus::Disabled)
            };

        if self.window.as_ref().is_some_and(|w| w.is_cancelled()) {
            return self.abort_checked(emit);
        }

        let correction_ms = if self.correction {
            round_tenths(self.clock.now().saturating_sub(start).as_secs_f64() * 1000.0)
        } else {
            0.0
        };
        let (early_jobs, progressive_trace) = match &self.progressive {
            Some(prog) => {
                let c = prog.counters(status);
                (c.early_jobs, Some(c.to_trace()))
            }
            None => (0, None),
        };

        // Join background workers BEFORE publishing Final/end so a panicked
        // superseded draft job cannot leak a spurious Final(Ok) event.
        let cleanup = self.cleanup_workers();
        if let Err(err) = cleanup {
            self.state = SessionState::Errored;
            self.committed.clear();
            return Err(err);
        }
        self.state = SessionState::Closed;

        emit(SessionEvent::Final {
            id: self.id.clone(),
            text,
            status,
            correction_ms,
            early_jobs,
            progressive: progressive_trace,
        });

        self.tracer.log_end(&EndTrace {
            review: self.review,
            status: status.as_str(),
            correction_ms,
            retries: self.stream.recognizer().retries(),
            early_jobs,
            progressive: progressive_trace,
        });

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

    fn fail_internal(&mut self) {
        self.state = SessionState::Errored;
        self.stream.cancel();
        self.committed.clear();
        let _ = self.cleanup_workers();
    }

    fn abort_checked(&mut self, emit: &mut impl FnMut(SessionEvent)) -> Result<(), SessionError> {
        match self.state {
            SessionState::Active => {}
            SessionState::Closed => return Ok(()),
            SessionState::Errored => return Err(SessionError::Terminated),
        }
        self.state = SessionState::Closed;
        self.stream.cancel();
        let cleanup = self.cleanup_workers();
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
    /// terminates this session before returning.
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
    /// [`SessionError::Stream`] on recognizer failure.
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

    /// Finish audio capture, flush remaining PCM, emit `Raw`, start the 15 s
    /// deadline, proofread, and emit `Final` + `End` (or `EndCancelled` if aborted).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Terminated`] if a prior call failed,
    /// [`SessionError::WorkerPanicked`] if the background proofreader panicked,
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
        let _ = self.cleanup_workers();
    }
}
