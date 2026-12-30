//! Progressive single-worker sentence proofreader with speculative prefix lookahead.

use std::{
    mem::DropGuard,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::{
    language::{LanguagePack, segment},
    literals::preserves_literals,
    prompts::WritingProfile,
    streaming::{Update, UpdateKind},
};

use super::{CorrectionStatus, CorrectionWindow, SessionError, visible};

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
    discard: Option<Arc<AtomicBool>>,
    reply: mpsc::SyncSender<JobOutcome>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JobKind {
    Crossing,
    Prefix,
    Tail,
    Final,
}

// The session collects its active job before submitting the next one.
// Only the preview tail may be replaced while the worker is busy.
#[derive(Default)]
struct PendingJobs {
    active: Option<WorkerJob>,
    tail: Option<WorkerJob>,
}

struct JobQueue {
    // None means closed. No lock is held during inference or a reply.
    pending: Mutex<Option<PendingJobs>>,
    ready: Condvar,
}

impl JobQueue {
    fn new() -> Self {
        Self {
            pending: Mutex::new(Some(PendingJobs::default())),
            ready: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Option<PendingJobs>> {
        self.pending.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn send(&self, job: WorkerJob, kind: JobKind) -> bool {
        let mut pending = self.lock();
        let Some(jobs) = pending.as_mut() else {
            return false;
        };
        if kind == JobKind::Tail {
            jobs.tail = Some(job);
        } else {
            debug_assert!(jobs.active.is_none());
            jobs.active = Some(job);
        }
        self.ready.notify_one();
        true
    }

    fn promote_tail(&self) {
        if let Some(jobs) = self.lock().as_mut()
            && let Some(tail) = jobs.tail.take()
        {
            debug_assert!(jobs.active.is_none());
            jobs.active = Some(tail);
        }
    }

    fn discard_tail(&self) {
        if let Some(jobs) = self.lock().as_mut() {
            jobs.tail = None;
        }
    }

    fn recv(&self) -> Option<WorkerJob> {
        let mut pending = self.lock();
        loop {
            let jobs = pending.as_mut()?;
            if let Some(job) = jobs.active.take().or_else(|| jobs.tail.take()) {
                return Some(job);
            }
            pending = self
                .ready
                .wait(pending)
                .unwrap_or_else(|err| err.into_inner());
        }
    }

    fn close(&self) {
        *self.lock() = None;
        self.ready.notify_one();
    }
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

/// One session and one background proofreading thread, which makes one model
/// call at a time.
///
/// Dropping or calling [`Self::close`] invalidates any in-flight draft job and
/// joins the worker thread before returning.
pub struct Proofreader {
    parts: Vec<String>,
    // A speculative split can have a different separator from an audio join.
    sources: Vec<(String, Option<String>)>,
    pack: Arc<LanguagePack>,
    pub(super) protected_fallback_blocks: usize,
    pending: Vec<String>,
    pending_has_literal: bool,
    crossing: Option<Crossing>,
    active: Option<ActiveJob>,
    // Correction of the block that a release right now would leave pending.
    // It counts as no early job and yields to every other one.
    tail: Option<ActiveJob>,
    sent_early: usize,
    failure: Option<CorrectionStatus>,
    previous: Option<(usize, Option<String>, usize)>,
    speculation: Option<(usize, String)>,
    replaced: bool,
    prefix_attempts: usize,
    prefix_reused: usize,
    worker_panicked: bool,
    jobs: Arc<JobQueue>,
    worker: Option<JoinHandle<()>>,
}

impl Proofreader {
    /// Start a progressive proofreader bound to a shared [`CorrectionWindow`],
    /// using the sentence rules of `pack`.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::ThreadSpawn`] if the background proofreading
    /// thread cannot be spawned.
    pub fn new(
        window: Arc<CorrectionWindow>,
        terms: Vec<String>,
        profile: WritingProfile,
        pack: Arc<LanguagePack>,
    ) -> Result<Self, SessionError> {
        let jobs = Arc::new(JobQueue::new());
        let worker_jobs = Arc::clone(&jobs);
        let worker = thread::Builder::new()
            .name("lexis-proofreader".to_owned())
            .spawn(move || {
                // Disconnect every queued reply on panic, even if the session
                // is waiting for a different job from the one that panicked.
                let jobs = DropGuard::new(worker_jobs, |jobs| jobs.close());
                while let Some(job) = jobs.recv() {
                    let outcome =
                        match window.apply_checked(job.discard, &job.text, &terms, profile) {
                            Ok(result) => JobOutcome::Done(result),
                            Err(_) => JobOutcome::BackendError,
                        };
                    let _ = job.reply.send(outcome);
                }
            })
            .map_err(|err| SessionError::ThreadSpawn(err.to_string()))?;
        Ok(Self {
            parts: Vec::new(),
            sources: Vec::new(),
            pack,
            protected_fallback_blocks: 0,
            pending: Vec::new(),
            pending_has_literal: false,
            crossing: None,
            active: None,
            tail: None,
            sent_early: 0,
            failure: None,
            previous: None,
            speculation: None,
            replaced: false,
            prefix_attempts: 0,
            prefix_reused: 0,
            worker_panicked: false,
            jobs,
            worker: Some(worker),
        })
    }

    /// Invalidate any active job and join the background worker thread.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::WorkerPanicked`] if the background proofreading
    /// thread panicked.
    pub fn close(&mut self) -> Result<(), SessionError> {
        self.invalidate();
        self.discard_tail();
        self.jobs.close();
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
        } else if status != CorrectionStatus::Ok || visible(&text).is_empty() {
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

    fn discard_tail(&mut self) {
        if let Some(tail) = self.tail.take() {
            tail.discard.store(true, Ordering::Release);
            self.jobs.discard_tail();
        }
    }

    fn keep_tail(&mut self, source: &str) -> bool {
        let keep = self.tail.as_ref().is_some_and(|tail| tail.source == source);
        if !keep {
            self.discard_tail();
        }
        keep
    }

    fn take_tail(&mut self, source: &str) -> Option<ActiveJob> {
        if self.keep_tail(source) {
            // A queued tail must survive the very next preview. If the worker
            // already took it, the same reply still serves the promoted job.
            self.jobs.promote_tail();
        }
        self.tail.take()
    }

    fn pending_source(&self) -> String {
        self.pending.join(self.pack.join().separator())
    }

    fn expected_tail(&self, event: &Update) -> String {
        let text = match (&self.speculation, segment::split(&self.pack, &event.text)) {
            (Some((start, prefix)), Some(split))
                if *start == event.start && split.prefix == prefix =>
            {
                split.rest
            }
            _ => event.text.as_str(),
        };
        let mut blocks: Vec<&str> = match &self.crossing {
            Some(crossing) if crossing.start == event.start => Vec::new(),
            _ => self.pending.iter().map(String::as_str).collect(),
        };
        if !text.is_empty() {
            blocks.push(text);
        }
        blocks.join(self.pack.join().separator())
    }

    fn anticipate(&mut self, event: &Update) {
        if self.failure.is_some() || self.worker_panicked {
            return;
        }
        let source = self.expected_tail(event);
        if !self.keep_tail(&source) && segment::complete(&self.pack, &source) {
            self.tail = self.send(source, JobKind::Tail);
        }
    }

    fn submit(&mut self, text: String, kind: JobKind) -> bool {
        let job = match self.take_tail(&text) {
            Some(tail) => Some(ActiveJob {
                prefix: kind == JobKind::Prefix,
                ..tail
            }),
            None => self.send(text, kind),
        };
        let sent = job.is_some();
        if sent {
            self.active = job;
            self.sent_early += 1;
        }
        sent
    }

    fn send(&mut self, text: String, kind: JobKind) -> Option<ActiveJob> {
        let discard = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let sent = self.jobs.send(
            WorkerJob {
                text: text.clone(),
                discard: (kind != JobKind::Final).then(|| Arc::clone(&discard)),
                reply: reply_tx,
            },
            kind,
        );
        if !sent {
            self.worker_panicked = true;
            self.failure = Some(CorrectionStatus::Unavailable);
            return None;
        }
        Some(ActiveJob {
            source: text,
            separator: None,
            prefix: kind == JobKind::Prefix,
            discard,
            rx: reply_rx,
            finished: None,
        })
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
                    let source = self.pending_source();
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
    /// prefix proofreading when stability and boundary guards pass. A preview
    /// that ends a sentence is also corrected in case it is the last one.
    pub fn observe(&mut self, event: &Update) {
        self.schedule(event);
        match event.kind {
            UpdateKind::Preview => self.anticipate(event),
            UpdateKind::Commit => {
                let source = self.pending_source();
                self.keep_tail(&source);
            }
            _ => {}
        }
    }

    fn schedule(&mut self, event: &Update) {
        if event.kind == UpdateKind::Review {
            self.invalidate();
            self.discard_tail();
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
            let source = self.pending_source();
            if self.submit(source, JobKind::Crossing) {
                self.crossing = Some(Crossing {
                    start: event.start,
                    result: None,
                });
            }
        } else if let Some(cand) = candidate && !self.crossing.as_ref().is_some_and(|crossing| {
            matches!(
                crossing.result,
                Some((_, status))
                    if !matches!(status, CorrectionStatus::Ok | CorrectionStatus::ProtectedValue)
            )
        }) && self.submit(cand.clone(), JobKind::Prefix)
        {
            self.speculation = Some((event.start, cand));
            self.prefix_attempts += 1;
        }
    }

    /// Finalize progressive proofreading for `raw`, joining any remaining
    /// pending block and enforcing whole-result source and literal invariants.
    #[must_use]
    pub fn apply(&mut self, raw: &str) -> (String, CorrectionStatus) {
        if self.speculation.is_some() || self.crossing.is_some() {
            self.invalidate();
        }
        self.collect();
        if self.failure.is_some() || self.pending.is_empty() {
            self.discard_tail();
        }
        if self.worker_panicked {
            return (
                raw.to_owned(),
                self.failure.unwrap_or(CorrectionStatus::Unavailable),
            );
        }
        if self.failure.is_none() && !self.pending.is_empty() {
            let source = self.pending_source();
            // The worker also takes this job, so a panic in a discarded one is
            // noticed before the backend runs again.
            let job = self
                .take_tail(&source)
                .or_else(|| self.send(source.clone(), JobKind::Final));
            let outcome = job.map_or(JobOutcome::WorkerDisconnected, ActiveJob::wait);
            match outcome {
                JobOutcome::Done(result) => self.accept(source, None, result),
                JobOutcome::BackendError => self.failure = Some(CorrectionStatus::Unavailable),
                JobOutcome::WorkerDisconnected => {
                    self.worker_panicked = true;
                    self.failure = Some(CorrectionStatus::Unavailable);
                }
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
