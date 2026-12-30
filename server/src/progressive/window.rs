//! Cooperative release deadline, cancellation gate, and proofreading backend contract.

use std::{
    error::Error,
    fmt,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use crate::{
    config::Proofreading,
    diagnostics::{Generation, Tracer},
    prompts::WritingProfile,
    replacements::Replacements,
};

use super::{
    CorrectionStatus, StopReason, validate_completed_text, validate_correction_output, visible,
};

/// Injectable monotonic clock for deterministic deadline and latency tests.
pub trait Clock: Send + Sync {
    /// Return monotonic elapsed duration since a fixed origin.
    fn now(&self) -> Duration;
}

/// Default monotonic clock backed by [`Instant`].
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// Anchor a new monotonic system clock at the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// Recoverable backend error from a proofreading call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofreadError {
    message: String,
}

impl ProofreadError {
    /// Create a new proofreading backend error.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ProofreadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ProofreadError {}

/// Generation metrics a [`ProofreadBackend`] can report for `lexis_trace`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationStats {
    /// Estimated input tokens.
    pub input_tokens: usize,
    /// Prompt tokens counted by the model.
    pub prompt_tokens: usize,
    /// Output tokens allowed for this request.
    pub budget: usize,
    /// Output tokens generated.
    pub output_tokens: usize,
    /// Whether generation stopped before the model ended its answer.
    pub truncated: bool,
}

/// Per-call cooperative cancellation and tracing context passed into [`ProofreadBackend::apply`].
pub struct CorrectionContext<'a> {
    window: &'a CorrectionWindow,
    raw: &'a str,
    validated_reply: OnceLock<String>,
    job_cancelled: Option<Arc<AtomicBool>>,
    generation: Mutex<Option<Generation>>,
}

impl<'a> CorrectionContext<'a> {
    /// Return whether the active session or this specific job has been stopped.
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.stop_reason().is_some()
    }

    /// Return the active stop reason in priority order (`cancelled`, `superseded`, `deadline`).
    #[must_use]
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.window.stop_reason_for(self.job_cancelled.as_deref())
    }

    /// Return whether the session-wide cancellation flag is set.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.window.is_cancelled()
    }

    /// Return the active release deadline, if `release()` has been called.
    #[must_use]
    pub fn deadline(&self) -> Option<Duration> {
        self.window.deadline()
    }

    /// Block until session cancellation is signalled or `timeout` elapses.
    ///
    /// Returns `true` if cancellation was signalled.
    #[must_use]
    pub fn wait_cancelled(&self, timeout: Duration) -> bool {
        self.window.wait_cancelled(timeout)
    }

    // A decorator can inspect the resident model's status before forwarding it.
    // Keep the original buffer for this call only, without cloning either string.
    pub(crate) fn validate_model_reply(
        &self,
        raw: &str,
        reply: String,
        finished: bool,
    ) -> (String, CorrectionStatus) {
        let result = validate_correction_output(raw, &reply, finished);
        if result.1 == CorrectionStatus::Ok && raw == self.raw {
            self.validated_reply.get_or_init(|| reply);
        }
        result
    }

    fn validate_completed_reply(&self, text: String) -> (String, CorrectionStatus) {
        // Only the exact text returned by validation for this source is trusted.
        // A wrapper may have changed either side before returning success.
        if self
            .validated_reply
            .get()
            .is_some_and(|reply| visible(reply) == text)
        {
            (text, CorrectionStatus::Ok)
        } else {
            validate_completed_text(self.raw, &text)
        }
    }

    /// Populate generation statistics for the active `lexis_trace` record.
    pub fn record_generation(&self, stats: GenerationStats) {
        let mut guard = match self.generation.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(gen_trace) = guard.as_mut() {
            gen_trace.input_tokens = stats.input_tokens;
            gen_trace.prompt_tokens = stats.prompt_tokens;
            gen_trace.budget = stats.budget;
            gen_trace.output_tokens = stats.output_tokens;
            gen_trace.truncated = stats.truncated;
        }
    }
}

/// A proofreader that corrects one block of text at a time.
pub trait ProofreadBackend: Send + Sync {
    /// Check readiness once at session open without waiting for recovery.
    /// Returning false keeps the entire session on its raw transcript.
    #[must_use]
    fn prepare_session(&self) -> bool {
        true
    }

    /// Drop the text and vocabulary kept from a dictation that was cancelled
    /// or lost, without waiting for the model.
    fn forget_session(&self) {}

    /// Proofread `raw` using session `terms` and `profile`, polling `ctx` for
    /// cooperative cancellation or deadline expiry.
    ///
    /// # Errors
    ///
    /// Returns [`ProofreadError`] when the backend is unavailable or fails.
    fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError>;
}

/// Lightweight cancellation latch shared with async signal paths so cancelling
/// a session never holds or drops the proofreading backend on an async executor.
#[derive(Default)]
pub(crate) struct CancelGate {
    cancelled: Mutex<bool>,
    changed: Condvar,
}

impl CancelGate {
    pub(crate) fn cancel(&self) {
        let mut guard = match self.cancelled.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = true;
        self.changed.notify_all();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        match self.cancelled.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    fn wait_cancelled(&self, timeout: Duration) -> bool {
        let guard = match self.cancelled.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if *guard {
            return true;
        }
        let result = self
            .changed
            .wait_timeout_while(guard, timeout, |flag| !*flag);
        match result {
            Ok((guard, _)) => *guard,
            Err(poisoned) => *poisoned.into_inner().0,
        }
    }
}

enum Outcome {
    Stopped(StopReason),
    Status(CorrectionStatus),
}

/// Shared release deadline and cancellation gate across all correction calls in a session.
pub struct CorrectionWindow {
    backend: Arc<dyn ProofreadBackend>,
    clock: Arc<dyn Clock>,
    tracer: Option<Arc<Tracer>>,
    replacements: Arc<Replacements>,
    release: Duration,
    cancelled: Arc<CancelGate>,
    deadline: Mutex<Option<Duration>>,
}

impl CorrectionWindow {
    /// Construct a correction window that allows `release` for all
    /// corrections once the raw transcript has been sent.
    #[must_use]
    pub fn new(
        backend: Arc<dyn ProofreadBackend>,
        clock: Arc<dyn Clock>,
        tracer: Option<Arc<Tracer>>,
        release: Duration,
    ) -> Self {
        Self {
            backend,
            clock,
            tracer,
            replacements: Arc::new(Replacements::default()),
            release,
            cancelled: Arc::new(CancelGate::default()),
            deadline: Mutex::new(None),
        }
    }

    /// Attach session replacement pairs so preservation is checked per block
    /// alongside protected literals.
    #[must_use]
    pub fn with_replacements(mut self, replacements: Arc<Replacements>) -> Self {
        self.replacements = replacements;
        self
    }

    /// Return the lightweight cancellation gate without retaining the proofreading backend.
    #[must_use]
    pub(crate) fn cancel_gate(&self) -> Arc<CancelGate> {
        Arc::clone(&self.cancelled)
    }

    /// Construct a correction window with [`SystemClock`], no tracer and the
    /// default release duration.
    #[must_use]
    pub fn with_system_clock(backend: Arc<dyn ProofreadBackend>) -> Self {
        Self::new(
            backend,
            Arc::new(SystemClock::new()),
            None,
            Proofreading::default().release(),
        )
    }

    /// Start the release deadline at the current clock reading.
    ///
    /// Call this only after the raw transcript has been emitted, so the final
    /// recognition never consumes proofreading time.
    pub fn release(&self) {
        let limit = self.clock.now().saturating_add(self.release);
        let mut guard = match self.deadline.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(limit);
    }

    /// Return the configured release deadline, or `None` before [`Self::release`].
    #[must_use]
    pub fn deadline(&self) -> Option<Duration> {
        match self.deadline.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Signal session-wide cancellation and wake any waiting proofreading calls.
    pub fn cancel(&self) {
        self.cancelled.cancel();
    }

    /// Drop what the backend keeps from this session. Call it once every
    /// correction has returned: a later one would bring the vocabulary back.
    pub fn forget(&self) {
        self.backend.forget_session();
    }

    /// Return whether session-wide cancellation has been signalled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.is_cancelled()
    }

    /// Wait up to `timeout` for session-wide cancellation.
    #[must_use]
    pub fn wait_cancelled(&self, timeout: Duration) -> bool {
        self.cancelled.wait_cancelled(timeout)
    }

    /// Return whether the session window is stopped (cancelled or past deadline).
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.stop_reason().is_some()
    }

    /// Return the session-level stop reason (ignoring job-local superseding flags).
    #[must_use]
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason_for(None)
    }

    fn stop_reason_for(&self, job_cancelled: Option<&AtomicBool>) -> Option<StopReason> {
        if self.is_cancelled() {
            return Some(StopReason::Cancelled);
        }
        if job_cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Some(StopReason::Superseded);
        }
        if self
            .deadline()
            .is_some_and(|limit| self.clock.now() >= limit)
        {
            return Some(StopReason::Deadline);
        }
        None
    }

    /// Run one proofreading call with an optional per-job superseding token,
    /// propagating backend errors to the caller.
    ///
    /// # Errors
    ///
    /// Returns [`ProofreadError`] if the backend fails; records `"unavailable"`
    /// in the diagnostics trace before returning.
    pub fn apply_checked(
        &self,
        job_cancelled: Option<Arc<AtomicBool>>,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        let early = job_cancelled.is_some();
        let active_tracer = self.tracer.as_deref().filter(|tracer| tracer.enabled());
        let generation = active_tracer.map(Generation::start);
        let ctx = CorrectionContext {
            window: self,
            raw,
            validated_reply: OnceLock::new(),
            job_cancelled,
            generation: Mutex::new(generation),
        };

        let finish_trace = |outcome: Outcome| {
            if let Some(tracer) = active_tracer {
                let guard = match ctx.generation.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(gen_trace) = guard.as_ref() {
                    let cause = match outcome {
                        Outcome::Stopped(reason) => reason.as_str(),
                        Outcome::Status(status) => gen_trace.cause(status),
                    };
                    gen_trace.finish(tracer, cause, early);
                }
            }
        };

        if let Some(reason) = ctx.stop_reason() {
            finish_trace(Outcome::Stopped(reason));
            return Ok((raw.to_owned(), CorrectionStatus::Incomplete));
        }

        match self.backend.apply(raw, terms, profile, &ctx) {
            Ok((text, status)) => {
                if let Some(reason) = ctx.stop_reason() {
                    finish_trace(Outcome::Stopped(reason));
                    Ok((raw.to_owned(), CorrectionStatus::Incomplete))
                } else {
                    let (validated_text, validated_status) = if status == CorrectionStatus::Ok {
                        let (validated_text, validated_status) = ctx.validate_completed_reply(text);
                        if validated_status == CorrectionStatus::Ok
                            && validated_text != raw
                            && !self.replacements.preserved(raw, &validated_text)
                        {
                            (raw.to_owned(), CorrectionStatus::ProtectedValue)
                        } else {
                            (validated_text, validated_status)
                        }
                    } else {
                        (raw.to_owned(), status)
                    };
                    finish_trace(Outcome::Status(validated_status));
                    Ok((validated_text, validated_status))
                }
            }
            Err(err) => {
                finish_trace(Outcome::Status(CorrectionStatus::Unavailable));
                Err(err)
            }
        }
    }

    /// Convenience wrapper over [`Self::apply_checked`] mapping backend errors to
    /// `(raw, CorrectionStatus::Unavailable)`.
    #[must_use]
    pub fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
    ) -> (String, CorrectionStatus) {
        self.apply_checked(None, raw, terms, profile)
            .unwrap_or_else(|_| (raw.to_owned(), CorrectionStatus::Unavailable))
    }
}
