//! Progressive single-worker sentence proofreader with speculative prefix lookahead.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::{
    diagnostics::ProgressiveCountersTrace,
    language::{self, LanguagePack, segment},
    literals::{preserves_literals, py_strip},
    prompts::{PromptError, WritingProfile},
    streaming::{Update, UpdateKind},
};

use super::{CorrectionStatus, CorrectionWindow, ProofreadBackend, SessionError};

/// Summary counters produced by [`Proofreader::counters`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProofreadCounters {
    /// Early background jobs submitted before release.
    pub early_jobs: usize,
    /// Speculative draft prefix jobs submitted.
    pub prefix_attempts: usize,
    /// Speculative prefix results reused in an `ok` final transcript.
    pub prefix_reused: usize,
    /// Speculative prefix attempts not reused (`prefix_attempts - prefix_reused`).
    pub prefix_rejected: usize,
    /// Confirmed blocks kept verbatim after a `protected_value` fallback.
    pub protected_fallback_blocks: usize,
}

impl ProofreadCounters {
    /// Convert into diagnostics trace counters.
    #[must_use]
    pub const fn to_trace(self) -> ProgressiveCountersTrace {
        ProgressiveCountersTrace {
            prefix_attempts: self.prefix_attempts,
            prefix_reused: self.prefix_reused,
            prefix_rejected: self.prefix_rejected,
            protected_fallback_blocks: self.protected_fallback_blocks,
        }
    }
}

#[derive(Debug)]
struct Crossing {
    start: usize,
    result: Option<(String, CorrectionStatus)>,
}

enum JobOutcome {
    Done((String, CorrectionStatus)),
    BackendError,
    WorkerDisconnected,
}

struct WorkerJob {
    text: String,
    terms: Arc<[String]>,
    profile: WritingProfile,
    discard: Arc<AtomicBool>,
    reply: mpsc::Sender<JobOutcome>,
}

struct ActiveJob {
    source: String,
    // Captured from the committed segment, never from a preview.
    separator: Option<String>,
    prefix: bool,
    discard: Arc<AtomicBool>,
    rx: mpsc::Receiver<JobOutcome>,
    finished: Option<JobOutcome>,
}

impl ActiveJob {
    fn is_done(&mut self) -> bool {
        if self.finished.is_some() {
            return true;
        }
        match self.rx.try_recv() {
            Ok(outcome) => {
                self.finished = Some(outcome);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.finished = Some(JobOutcome::WorkerDisconnected);
                true
            }
        }
    }

    fn wait_timeout(&mut self, timeout: Duration) -> bool {
        if self.finished.is_some() {
            return true;
        }
        match self.rx.recv_timeout(timeout) {
            Ok(outcome) => {
                self.finished = Some(outcome);
                true
            }
            Err(mpsc::RecvTimeoutError::Timeout) => false,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.finished = Some(JobOutcome::WorkerDisconnected);
                true
            }
        }
    }

    fn wait(mut self) -> JobOutcome {
        if let Some(outcome) = self.finished.take() {
            return outcome;
        }
        self.rx.recv().unwrap_or(JobOutcome::WorkerDisconnected)
    }
}

/// One session, one background proofreading thread, and at most one outstanding
/// model call.
///
/// Dropping or calling
/// [`Self::close`] invalidates any in-flight draft job and joins the worker
/// thread before returning.
pub struct Proofreader {
    window: Arc<CorrectionWindow>,
    terms: Arc<[String]>,
    profile: WritingProfile,
    parts: Vec<String>,
    // A speculative split can have a different separator from an audio join.
    sources: Vec<(String, Option<String>)>,
    pack: Arc<LanguagePack>,
    pub(super) protected_fallback_blocks: usize,
    pending: Vec<String>,
    pending_has_literal: bool,
    crossing: Option<Crossing>,
    active: Option<ActiveJob>,
    sent_early: usize,
    failure: Option<CorrectionStatus>,
    previous: Option<(usize, Option<String>, usize)>,
    speculation: Option<(usize, String)>,
    replaced: bool,
    prefix_attempts: usize,
    prefix_reused: usize,
    worker_panicked: bool,
    job_tx: Option<mpsc::Sender<WorkerJob>>,
    worker: Option<JoinHandle<()>>,
}

impl Proofreader {
    /// Start a progressive proofreader bound to a shared [`CorrectionWindow`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::ThreadSpawn`] if the background proofreading
    /// thread cannot be spawned.
    pub fn new(
        window: Arc<CorrectionWindow>,
        terms: Vec<String>,
        profile: WritingProfile,
    ) -> Result<Self, SessionError> {
        let pack = language::french_shared().map_err(PromptError::from)?;
        Self::with_pack(window, terms, profile, pack)
    }

    pub(super) fn with_pack(
        window: Arc<CorrectionWindow>,
        terms: Vec<String>,
        profile: WritingProfile,
        pack: Arc<LanguagePack>,
    ) -> Result<Self, SessionError> {
        let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
        let worker_window = Arc::clone(&window);
        let worker = thread::Builder::new()
            .name("lexis-proofreader".to_owned())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let outcome = match worker_window.apply_checked(
                        Some(job.discard),
                        &job.text,
                        &job.terms,
                        job.profile,
                    ) {
                        Ok(result) => JobOutcome::Done(result),
                        Err(_) => JobOutcome::BackendError,
                    };
                    let _ = job.reply.send(outcome);
                }
            })
            .map_err(|err| SessionError::ThreadSpawn(err.to_string()))?;
        Ok(Self {
            window,
            terms: Arc::from(terms),
            profile,
            parts: Vec::new(),
            sources: Vec::new(),
            pack,
            protected_fallback_blocks: 0,
            pending: Vec::new(),
            pending_has_literal: false,
            crossing: None,
            active: None,
            sent_early: 0,
            failure: None,
            previous: None,
            speculation: None,
            replaced: false,
            prefix_attempts: 0,
            prefix_reused: 0,
            worker_panicked: false,
            job_tx: Some(job_tx),
            worker: Some(worker),
        })
    }

    /// Convenience constructor wrapping a [`ProofreadBackend`] in a default [`CorrectionWindow`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::ThreadSpawn`] if the background proofreading
    /// thread cannot be spawned.
    pub fn with_backend(
        backend: Arc<dyn ProofreadBackend>,
        terms: Vec<String>,
        profile: WritingProfile,
    ) -> Result<Self, SessionError> {
        Self::new(
            Arc::new(CorrectionWindow::with_system_clock(backend)),
            terms,
            profile,
        )
    }

    /// Invalidate any active job and join the background worker thread.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::WorkerPanicked`] if the background proofreading
    /// thread panicked.
    pub fn close(&mut self) -> Result<(), SessionError> {
        self.invalidate();
        self.job_tx.take();
        let joined_panicked = self
            .worker
            .take()
            .is_some_and(|handle| handle.join().is_err());
        if joined_panicked {
            self.worker_panicked = true;
        }
        if self.worker_panicked {
            return Err(SessionError::WorkerPanicked);
        }
        Ok(())
    }

    /// Return the number of early jobs submitted before `apply()`.
    #[must_use]
    pub const fn sent_early(&self) -> usize {
        self.sent_early
    }

    /// Return currently accepted proofread parts (confirmed blocks only).
    #[must_use]
    pub fn parts(&self) -> &[String] {
        &self.parts
    }

    /// Return whether a background job handle is currently tracked.
    #[must_use]
    pub const fn has_active_job(&self) -> bool {
        self.active.is_some()
    }

    /// Block up to `timeout` waiting for the current background job to complete
    /// (without collecting it yet). Returns `true` if no job is active or it finished.
    pub fn wait_active(&mut self, timeout: Duration) -> bool {
        match self.active.as_mut() {
            Some(job) => job.wait_timeout(timeout),
            None => true,
        }
    }

    /// Return final progressive proofreading counters for a given final `status`.
    #[must_use]
    pub const fn counters(&self, status: CorrectionStatus) -> ProofreadCounters {
        let reused = if matches!(status, CorrectionStatus::Ok) {
            self.prefix_reused
        } else {
            0
        };
        ProofreadCounters {
            early_jobs: self.sent_early,
            prefix_attempts: self.prefix_attempts,
            prefix_reused: reused,
            prefix_rejected: self.prefix_attempts.saturating_sub(reused),
            protected_fallback_blocks: self.protected_fallback_blocks,
        }
    }

    fn accept(
        &mut self,
        source: String,
        separator: Option<String>,
        result: (String, CorrectionStatus),
    ) {
        let (text, status) = result;
        if status == CorrectionStatus::ProtectedValue && text == source {
            self.protected_fallback_blocks += 1;
        } else if status != CorrectionStatus::Ok || py_strip(&text).is_empty() {
            self.failure = Some(if status != CorrectionStatus::Ok {
                status
            } else {
                CorrectionStatus::Invalid
            });
            return;
        }
        self.sources.push((source, separator));
        self.parts.push(text);
    }

    fn invalidate(&self) {
        if let Some(active) = &self.active {
            active.discard.store(true, Ordering::Release);
        }
    }

    fn collect(&mut self) {
        let Some(mut active) = self.active.take() else {
            return;
        };
        let discard = Arc::clone(&active.discard);
        let source = std::mem::take(&mut active.source);
        let separator = active.separator.take();
        let prefix = active.prefix;
        let result = match active.wait() {
            JobOutcome::Done(res) => res,
            JobOutcome::BackendError => (String::new(), CorrectionStatus::Unavailable),
            JobOutcome::WorkerDisconnected => {
                // Record a panicked worker even when the job was superseded (`discard == true`)
                // so `apply()` never reenters a potentially poisoned backend.
                self.worker_panicked = true;
                self.failure = Some(CorrectionStatus::Unavailable);
                self.invalidate();
                return;
            }
        };
        if !discard.load(Ordering::Acquire) {
            if let Some(crossing) = self.crossing.as_mut() {
                crossing.result = Some(result);
            } else {
                let ok = result.1 == CorrectionStatus::Ok;
                self.accept(source, separator, result);
                if prefix && ok {
                    self.prefix_reused += 1;
                }
            }
        }
    }

    fn submit(&mut self, text: String, prefix: bool) -> bool {
        let discard = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = mpsc::channel();
        let sent = self.job_tx.as_ref().is_some_and(|tx| {
            tx.send(WorkerJob {
                text: text.clone(),
                terms: Arc::clone(&self.terms),
                profile: self.profile,
                discard: Arc::clone(&discard),
                reply: reply_tx,
            })
            .is_ok()
        });
        if !sent {
            self.worker_panicked = true;
            self.failure = Some(CorrectionStatus::Unavailable);
            return false;
        }
        self.active = Some(ActiveJob {
            source: text,
            separator: None,
            prefix,
            discard,
            rx: reply_rx,
            finished: None,
        });
        self.sent_early += 1;
        true
    }

    fn push_pending(&mut self, text: &str) {
        self.pending_has_literal |= segment::has_boundary_literal(text);
        self.pending.push(text.to_owned());
    }

    fn clear_pending(&mut self) {
        self.pending.clear();
        self.pending_has_literal = false;
    }

    fn commit(&mut self, event: &Update) {
        let mut text = event.text.as_str();
        self.previous = None;
        self.replaced = false;
        if let Some(split) = self.crossing.take() {
            if split.start == event.start
                && !self.pending_has_literal
                && self
                    .pending
                    .last()
                    .is_some_and(|last| segment::boundary(&self.pack, last, text, true))
            {
                if let Some(result) = split.result {
                    let source = self.pending.join(self.pack.join().separator());
                    self.accept(source, None, result);
                    if self.failure.is_some() {
                        self.invalidate();
                        return;
                    }
                }
                self.clear_pending();
            } else {
                self.invalidate();
                self.speculation = None;
            }
        }
        if let Some((start, prefix)) = self.speculation.take() {
            if start == event.start
                && let Some(split) = segment::split(&self.pack, text)
                && split.prefix == prefix
                && let Some(active) = self.active.as_mut()
            {
                active.separator = Some(split.separator.to_owned());
                text = split.rest;
            } else {
                self.invalidate();
            }
        }
        if !text.is_empty() {
            self.push_pending(text);
        }
    }

    /// Observe one streaming update, scheduling early crossing or speculative
    /// prefix proofreading when stability and boundary guards pass.
    pub fn observe(&mut self, event: &Update) {
        if event.kind == UpdateKind::Review {
            self.invalidate();
            self.failure = Some(CorrectionStatus::NeedsReview);
        }
        if self.failure.is_some() || self.worker_panicked {
            return;
        }
        if event.kind == UpdateKind::Commit {
            self.commit(event);
            return;
        }
        if event.kind != UpdateKind::Preview {
            return;
        }

        let prefix = segment::split(&self.pack, &event.text).map(|split| split.prefix.to_owned());
        let candidate = match (&prefix, &self.previous) {
            (Some(curr), Some((prev_start, Some(prev_prefix), prev_end)))
                if *prev_start == event.start && prev_prefix == curr && event.end > *prev_end =>
            {
                Some(curr.clone())
            }
            _ => None,
        };
        self.previous = Some((event.start, prefix, event.end));

        let submit_pending = !self.pending.is_empty() && self.crossing.is_none();
        if submit_pending {
            if self.pending_has_literal
                || !self
                    .pending
                    .last()
                    .is_some_and(|last| segment::boundary(&self.pack, last, &event.text, false))
            {
                return;
            }
        } else if candidate.is_none() {
            return;
        }

        if let Some(active) = self.active.as_mut() {
            if !active.is_done() {
                return;
            }
            if let Some((start, spec_prefix)) = &self.speculation {
                if self.replaced
                    || *start != event.start
                    || candidate.as_deref() == Some(spec_prefix.as_str())
                {
                    return;
                }
                self.invalidate();
                self.replaced = true;
            }
            self.collect();
            if self.failure.is_some() {
                return;
            }
        }

        if submit_pending {
            let source = self.pending.join(self.pack.join().separator());
            if self.submit(source, false) {
                self.crossing = Some(Crossing {
                    start: event.start,
                    result: None,
                });
            }
        } else if let Some(cand) = candidate
            && self.submit(cand.clone(), true)
        {
            self.speculation = Some((event.start, cand));
            self.prefix_attempts += 1;
        }
    }

    /// Finalize progressive proofreading for `raw`, joining any remaining
    /// pending block and enforcing whole-result source and literal invariants.
    #[must_use]
    pub fn apply(
        &mut self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
    ) -> (String, CorrectionStatus) {
        if self.speculation.is_some() || self.crossing.is_some() {
            self.invalidate();
        }
        self.collect();
        if self.worker_panicked {
            return (
                raw.to_owned(),
                self.failure.unwrap_or(CorrectionStatus::Unavailable),
            );
        }
        if self.failure.is_none() && !self.pending.is_empty() {
            let source = self.pending.join(self.pack.join().separator());
            match self.window.apply_checked(None, &source, terms, profile) {
                Ok(result) => self.accept(source, None, result),
                Err(_) => self.failure = Some(CorrectionStatus::Unavailable),
            }
        }
        if let Some(failure) = self.failure {
            return (raw.to_owned(), failure);
        }
        let mut rest = raw;
        let mut text = String::with_capacity(raw.len());
        let mut before = "";
        for ((source, after), part) in self.sources.iter().zip(&self.parts) {
            let Some(tail) = rest
                .strip_prefix(before)
                .and_then(|s| s.strip_prefix(source))
            else {
                return (raw.to_owned(), CorrectionStatus::Invalid);
            };
            rest = tail;
            text.push_str(before);
            text.push_str(part);
            before = after.as_deref().unwrap_or(self.pack.join().separator());
        }
        if !rest.is_empty() {
            return (raw.to_owned(), CorrectionStatus::Invalid);
        }
        if (self.protected_fallback_blocks > 0 && text == raw) || !preserves_literals(raw, &text) {
            return (raw.to_owned(), CorrectionStatus::ProtectedValue);
        }
        (text, CorrectionStatus::Ok)
    }
}

impl Drop for Proofreader {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
