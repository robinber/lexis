//! Resident, thread-affine proofreading model shared by every session.

use std::{
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use lexis_engine::{
    ChatModel, ChatOptions, Control, EngineError, ProofreadEngine, ProofreadOutput,
    ProofreadRequest,
};

use crate::{
    config::Proofreading,
    language::LanguagePack,
    progressive::{
        CorrectionContext, CorrectionStatus, GenerationStats, ProofreadBackend, ProofreadError,
        validate_correction_output,
    },
    prompts::{CorrectionInput, WritingProfile, correction_input},
};

/// How often a waiting caller rechecks its stop conditions.
const STOP_POLL: Duration = Duration::from_millis(5);

struct Job {
    user: CorrectionInput,
    raw: String,
    budget: usize,
    deadline: Instant,
    cancelled: Arc<AtomicBool>,
    reply: SyncSender<Result<ProofreadOutput, EngineError>>,
}

enum Task {
    Correct(Job),
    Forget,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    Ready,
    #[default]
    Recovering,
    Failed(EngineError),
    Closed,
}

fn unavailable(error: impl std::fmt::Display) -> ProofreadError {
    ProofreadError::new(format!("Proofreading failed: {error}"))
}

fn check_state(state: State) -> Result<(), ProofreadError> {
    match state {
        State::Ready => Ok(()),
        State::Recovering => Err(unavailable("model recovering")),
        State::Failed(error) => Err(unavailable(format!("recovery failed: {error}"))),
        State::Closed => Err(unavailable("closed")),
    }
}

struct CoordinatorState {
    availability: State,
    pending: Option<Job>,
    forget: bool,
    busy: bool,
    #[cfg(test)]
    waiters: usize,
    #[cfg(test)]
    wait_poll: Duration,
}

// Single lock and condvar for both model availability and the single-slot
// request rendezvous. Loading, inference and cancellation callbacks always run
// outside this lock.
struct Coordinator {
    state: Mutex<CoordinatorState>,
    changed: Condvar,
    closed: AtomicBool,
}

impl Coordinator {
    fn new() -> Self {
        Self {
            state: Mutex::new(CoordinatorState {
                availability: State::Recovering,
                pending: None,
                forget: false,
                busy: false,
                #[cfg(test)]
                waiters: 0,
                #[cfg(test)]
                wait_poll: STOP_POLL,
            }),
            changed: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    fn wait_for_waiter(&self) {
        let (state, _) = self
            .changed
            .wait_timeout_while(self.lock(), Duration::from_secs(3), |s| s.waiters == 0)
            .unwrap_or_else(|err| err.into_inner());
        assert!(
            state.waiters > 0,
            "waiting caller never entered mailbox wait"
        );
    }

    fn lock(&self) -> MutexGuard<'_, CoordinatorState> {
        self.state.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn set_availability(&self, next: State) {
        if next == State::Closed {
            // Publish closure atomically so warmup cancellation predicates
            // observe shutdown without taking the coordinator mutex.
            self.closed.store(true, Ordering::Release);
        }
        let mut state = self.lock();
        if state.availability == State::Closed {
            return;
        }
        state.availability = next;
        match next {
            State::Ready => state.busy = false,
            State::Recovering | State::Failed(_) => {}
            State::Closed => state.pending = None,
        }
        self.changed.notify_all();
    }

    fn wait_for_retry(&self, error: EngineError) -> bool {
        self.set_availability(State::Failed(error));
        let state = self
            .changed
            .wait_while(self.lock(), |state| {
                matches!(state.availability, State::Failed(_))
            })
            .unwrap_or_else(|err| err.into_inner());
        state.availability == State::Recovering
    }

    fn take(&self) -> Option<Task> {
        let mut state = self
            .changed
            .wait_while(self.lock(), |s| {
                s.availability != State::Closed && s.pending.is_none() && !s.forget
            })
            .unwrap_or_else(|err| err.into_inner());
        if state.availability == State::Closed {
            state.pending = None;
            return None;
        }
        // A waiting job belongs to a later dictation than the forgotten one.
        if std::mem::take(&mut state.forget) {
            return Some(Task::Forget);
        }
        let job = state.pending.take()?;
        state.busy = true;
        Some(Task::Correct(job))
    }

    fn finish_job(&self) {
        let mut state = self.lock();
        state.busy = false;
        self.changed.notify_all();
    }

    fn close(&self) {
        self.set_availability(State::Closed);
    }
}

struct CoordinatorOwnerGuard(Arc<Coordinator>);

impl Drop for CoordinatorOwnerGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Synchronous adapter. Only owned requests and their replies cross threads.
/// The model is constructed, warmed up, used and destroyed on its owner thread.
pub struct ProofreadModel {
    pack: Arc<LanguagePack>,
    settings: Proofreading,
    coordinator: Arc<Coordinator>,
    owner: Option<JoinHandle<()>>,
}

impl ProofreadModel {
    /// Load a chat model and warm it up with the prompt and sample of `pack`.
    ///
    /// # Errors
    ///
    /// Returns an error if thread creation, prompt preparation, model loading
    /// or warmup fails, or if the configured budget exceeds the model's limit.
    pub fn load(
        model: &std::path::Path,
        pack: Arc<LanguagePack>,
        settings: &Proofreading,
        startup_cancel: Option<Arc<AtomicBool>>,
        startup_deadline: Option<Instant>,
    ) -> Result<Self, ProofreadError> {
        let model = model.to_owned();
        let options = settings.clone();
        Self::spawn_controlled(
            pack,
            settings.clone(),
            startup_cancel,
            startup_deadline,
            move || {
                let engine = ChatModel::load(
                    &model,
                    ChatOptions {
                        architecture: &options.architecture,
                        context_tokens: options.context_tokens,
                        speculative: options.speculative,
                    },
                )?;
                if options.budget.max > engine.limits().max_tokens {
                    return Err(EngineError::InvalidInput("token budget"));
                }
                Ok(engine)
            },
        )
    }

    #[cfg(test)]
    fn spawn<E: ProofreadEngine>(
        pack: Arc<LanguagePack>,
        open: impl FnMut() -> Result<E, EngineError> + Send + 'static,
    ) -> Result<Self, ProofreadError> {
        Self::spawn_controlled(pack, Proofreading::default(), None, None, open)
    }

    fn spawn_controlled<E: ProofreadEngine>(
        pack: Arc<LanguagePack>,
        settings: Proofreading,
        startup_cancel: Option<Arc<AtomicBool>>,
        startup_deadline: Option<Instant>,
        mut open: impl FnMut() -> Result<E, EngineError> + Send + 'static,
    ) -> Result<Self, ProofreadError> {
        if startup_cancel
            .as_deref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(unavailable(EngineError::Cancelled));
        }
        if startup_deadline.is_some_and(|limit| Instant::now() >= limit) {
            return Err(unavailable(EngineError::DeadlineExceeded));
        }
        let input = correction_input(&pack, WritingProfile::default(), &[], pack.warmup())
            .map_err(unavailable)?;
        let owner_pack = Arc::clone(&pack);
        let owner_settings = settings.clone();
        // Single-slot rendezvous gives backpressure without parking a stale
        // transcript or dictionary behind another session or a model reload.
        let coordinator = Arc::new(Coordinator::new());
        let owner_coordinator = Arc::clone(&coordinator);
        let (ready, startup) = mpsc::sync_channel(1);
        let owner = thread::Builder::new()
            .name("lexis-proofread-model".into())
            .spawn(move || {
                let _owner_guard = CoordinatorOwnerGuard(Arc::clone(&owner_coordinator));
                let system = owner_pack.correction_prompt();
                let warmup = owner_pack.warmup();
                let mut activate =
                    |deadline: Option<Instant>, startup_flag: Option<&AtomicBool>| {
                        let cancelled = || {
                            owner_coordinator.is_closed()
                                || startup_flag.is_some_and(|flag| flag.load(Ordering::Acquire))
                        };
                        if cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        if deadline.is_some_and(|limit| Instant::now() >= limit) {
                            return Err(EngineError::DeadlineExceeded);
                        }
                        let mut engine = open()?;
                        if cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        if deadline.is_some_and(|limit| Instant::now() >= limit) {
                            return Err(EngineError::DeadlineExceeded);
                        }
                        let warmup_limit = Instant::now() + owner_settings.request();
                        let effective_deadline =
                            deadline.map_or(warmup_limit, |overall| overall.min(warmup_limit));
                        let output = engine.proofread(
                            ProofreadRequest {
                                system,
                                user: &input.text,
                                context_len: input.context_len,
                                draft: warmup,
                                max_tokens: owner_settings.budget.output_tokens(warmup),
                            },
                            Control {
                                deadline: Some(effective_deadline),
                                cancelled: Some(&cancelled),
                            },
                        )?;
                        if validate_correction_output(warmup, &output.text, output.eos).1
                            != CorrectionStatus::Ok
                        {
                            return Err(EngineError::InvalidOutput);
                        }
                        Ok(engine)
                    };
                let mut resident = match activate(startup_deadline, startup_cancel.as_deref()) {
                    Ok(engine) => engine,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                owner_coordinator.set_availability(State::Ready);
                if ready.send(Ok(())).is_err() {
                    return;
                }
                while let Some(task) = owner_coordinator.take() {
                    let reload = match task {
                        Task::Forget => {
                            let failed = resident.forget().is_err();
                            if failed {
                                owner_coordinator.set_availability(State::Recovering);
                            }
                            failed
                        }
                        Task::Correct(job) => {
                            // This bit carries no other data. Request and result
                            // visibility are synchronized by the coordinator and reply channel.
                            let cancelled = || job.cancelled.load(Ordering::Relaxed);
                            let result = resident.proofread(
                                ProofreadRequest {
                                    system,
                                    user: &job.user.text,
                                    context_len: job.user.context_len,
                                    draft: &job.raw,
                                    max_tokens: job.budget,
                                },
                                Control {
                                    deadline: Some(job.deadline),
                                    cancelled: Some(&cancelled),
                                },
                            );
                            let reload = matches!(
                                result,
                                Err(EngineError::NativeFailure(_)
                                    | EngineError::InvalidOutput
                                    | EngineError::SessionClosed)
                            );
                            if reload {
                                owner_coordinator.set_availability(State::Recovering);
                            }
                            drop((job.user, job.raw));
                            if !reload {
                                owner_coordinator.finish_job();
                            }
                            // The reply acknowledges that even cancelled inference has
                            // stopped and released the request. Never replay it.
                            let _ = job.reply.send(result);
                            reload
                        }
                    };
                    if reload {
                        drop(resident);
                        // Failed warmups belong to recovery, never to the next
                        // request. Only a later session may schedule a retry.
                        resident = loop {
                            match activate(Some(Instant::now() + owner_settings.recovery()), None) {
                                Ok(engine) => break engine,
                                Err(error) if owner_coordinator.wait_for_retry(error) => continue,
                                Err(_) => return,
                            }
                        };
                        owner_coordinator.set_availability(State::Ready);
                    }
                }
            })
            .map_err(unavailable)?;
        let backend = Self {
            pack,
            settings,
            coordinator,
            owner: Some(owner),
        };
        startup.recv().map_err(unavailable)?.map_err(unavailable)?;
        Ok(backend)
    }

    fn check_ready(&self) -> Result<(), ProofreadError> {
        check_state(self.coordinator.lock().availability)
    }

    #[cfg(test)]
    fn set_wait_poll(&self, poll: Duration) {
        self.coordinator.lock().wait_poll = poll;
    }
}

impl Drop for ProofreadModel {
    fn drop(&mut self) {
        self.coordinator.close();
        if let Some(owner) = self.owner.take() {
            // A panicked owner already closed the coordinator and disconnected replies.
            let _ = owner.join();
        }
    }
}

impl ProofreadBackend for ProofreadModel {
    fn prepare_session(&self) -> bool {
        if self.owner.as_ref().is_none_or(JoinHandle::is_finished) {
            return false;
        }
        let mut state = self.coordinator.lock();
        if matches!(state.availability, State::Failed(_)) {
            state.availability = State::Recovering;
            self.coordinator.changed.notify_all();
        }
        state.availability == State::Ready
    }

    fn forget_session(&self) {
        self.coordinator.lock().forget = true;
        self.coordinator.changed.notify_all();
    }

    fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        let deadline = Instant::now() + self.settings.request();
        let stopped = || ctx.stopped() || Instant::now() >= deadline;
        let incomplete = || Ok((raw.to_owned(), CorrectionStatus::Incomplete));
        if stopped() {
            return incomplete();
        }
        self.check_ready()?;
        let budget = &self.settings.budget;
        let stats = GenerationStats {
            input_tokens: budget.input_tokens(raw),
            budget: budget.output_tokens(raw),
            ..GenerationStats::default()
        };
        ctx.record_generation(stats);
        let (reply, result) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut job = Some(Job {
            user: correction_input(&self.pack, profile, terms, raw).map_err(unavailable)?,
            raw: raw.to_owned(),
            budget: stats.budget,
            deadline,
            cancelled: Arc::clone(&cancelled),
            reply,
        });
        loop {
            if stopped() {
                return incomplete();
            }
            let mut guard = self.coordinator.lock();
            if guard.availability == State::Closed {
                return Err(unavailable("owner stopped"));
            }
            check_state(guard.availability)?;
            if !guard.busy && guard.pending.is_none() {
                guard.pending = job.take();
                self.coordinator.changed.notify_all();
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return incomplete();
            }
            #[cfg(test)]
            let poll = guard.wait_poll;
            #[cfg(not(test))]
            let poll = STOP_POLL;
            #[cfg(test)]
            {
                guard.waiters += 1;
                self.coordinator.changed.notify_all();
            }
            let (guard, _) = self
                .coordinator
                .changed
                .wait_timeout_while(guard, remaining.min(poll), |s| {
                    s.availability == State::Ready && (s.busy || s.pending.is_some())
                })
                .unwrap_or_else(|err| err.into_inner());
            #[cfg(test)]
            {
                let mut guard = guard;
                guard.waiters = guard.waiters.saturating_sub(1);
                drop(guard);
            }
            #[cfg(not(test))]
            drop(guard);
        }
        let output = loop {
            if stopped() {
                cancelled.store(true, Ordering::Relaxed);
                // Wait for the owner's acknowledgement, even for superseded
                // jobs. A disconnected sender also means inference ended.
                let _ = result.recv();
                return incomplete();
            }
            match result.recv_timeout(STOP_POLL) {
                Ok(output) => break output,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return Err(unavailable("owner stopped")),
            }
        };
        if stopped() {
            return incomplete();
        }
        match output {
            Ok(output) => {
                let result = ctx.validate_model_reply(raw, output.text, output.eos);
                ctx.record_generation(GenerationStats {
                    prompt_tokens: output.prompt_tokens,
                    output_tokens: output.output_tokens,
                    truncated: !output.eos,
                    ..stats
                });
                Ok(result)
            }
            Err(EngineError::Cancelled | EngineError::DeadlineExceeded) => incomplete(),
            Err(EngineError::ContextTooLong) => {
                Ok((raw.to_owned(), CorrectionStatus::ContextTooLong))
            }
            Err(error) => Err(unavailable(error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::Config,
        diagnostics::{TraceClock, TraceConfig, Tracer, VecSink},
        progressive::{
            Clock, CorrectionWindow, DictationSession, SessionConfig, SessionEvent,
            SessionResources, StopReason, SystemClock,
        },
        prompts::PromptError,
        streaming::{DecodedSegment, FRAME_BYTES, SegmentRecognizer, StreamError},
    };
    use lexis_engine::MockProofreader;
    use std::{collections::BTreeMap, error::Error, rc::Rc, sync::OnceLock};

    // Any valid pack serves these tests. They only compare with its own text.
    fn pack() -> &'static Arc<LanguagePack> {
        static PACK: OnceLock<Arc<LanguagePack>> = OnceLock::new();
        PACK.get_or_init(crate::language::french)
    }

    fn shared_pack() -> Arc<LanguagePack> {
        Arc::clone(pack())
    }

    fn warmup_prompt() -> &'static str {
        pack().warmup()
    }

    fn correction_prompt() -> &'static str {
        pack().correction_prompt()
    }

    fn user_message(
        profile: WritingProfile,
        terms: &[String],
        raw: &str,
    ) -> Result<String, PromptError> {
        Ok(correction_input(pack(), profile, terms, raw)?.text)
    }

    fn request_limit() -> Duration {
        Proofreading::default().request()
    }

    fn release() -> Duration {
        Proofreading::default().release()
    }

    struct Script<F>(F);

    fn wait_for(backend: &ProofreadModel, expected: State) {
        let coordinator = &backend.coordinator;
        let (state, _) = coordinator
            .changed
            .wait_timeout_while(coordinator.lock(), Duration::from_secs(3), |s| {
                s.availability != expected
            })
            .unwrap_or_else(|err| err.into_inner());
        assert_eq!(state.availability, expected);
    }

    impl<F> ProofreadEngine for Script<F>
    where
        F: FnMut(ProofreadRequest<'_>, Control<'_>) -> Result<ProofreadOutput, EngineError>,
    {
        fn proofread(
            &mut self,
            request: ProofreadRequest<'_>,
            control: Control<'_>,
        ) -> Result<ProofreadOutput, EngineError> {
            (self.0)(request, control)
        }
    }

    #[test]
    fn selected_pack_drives_warmup_and_dictation_across_recovery() -> Result<(), Box<dyn Error>> {
        let mut data = crate::language::test_pack();
        data["code"] = "xx".into();
        data["correction_prompt"] = "x".into();
        data["warmup"] = "y".into();
        data["correction_fields"] = serde_json::json!({
            "profile": "x", "dictionary": "y", "transcript": "z"
        });
        let pack = Arc::new(LanguagePack::parse(data.to_string().as_bytes())?);
        let mut attempt = 0;
        let backend = ProofreadModel::spawn(pack, move || {
            attempt += 1;
            let mut first = true;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    assert_eq!(req.system, "x");
                    if std::mem::take(&mut first) {
                        assert_eq!(req.user, r#"{"x": "codex", "y": [], "z": "y"}"#);
                        return MockProofreader::new("y").proofread(req, ctl);
                    }
                    assert_eq!(req.user, r#"{"x": "terminal", "y": ["x"], "z": "z"}"#);
                    if attempt == 1 {
                        return Err(EngineError::InvalidOutput);
                    }
                    MockProofreader::new("x").proofread(req, ctl)
                },
            ))
        })?;
        let backend = Arc::new(backend);
        let window = CorrectionWindow::with_system_clock(backend.clone());
        let apply = || window.apply("z", &["x".into()], WritingProfile::Terminal);
        assert_eq!(apply(), ("z".to_owned(), CorrectionStatus::Unavailable));
        wait_for(&backend, State::Ready);
        assert_eq!(apply(), ("x".to_owned(), CorrectionStatus::Ok));
        Ok(())
    }

    #[test]
    fn a_discarded_dictation_is_forgotten_before_the_next_one() -> Result<(), Box<dyn Error>> {
        struct Recorder(Arc<Mutex<Vec<String>>>);
        impl Recorder {
            fn push(&self, entry: &str) {
                let mut log = self.0.lock().unwrap_or_else(|err| err.into_inner());
                log.push(entry.to_owned());
            }
        }
        impl ProofreadEngine for Recorder {
            fn proofread(
                &mut self,
                request: ProofreadRequest<'_>,
                control: Control<'_>,
            ) -> Result<ProofreadOutput, EngineError> {
                self.push(request.draft);
                let context = request.user.get(..request.context_len);
                assert!(context.is_some_and(|text| text.ends_with(": \"")));
                MockProofreader::new(request.draft).proofread(request, control)
            }

            fn forget(&mut self) -> Result<(), EngineError> {
                self.push("forget");
                Ok(())
            }
        }

        let log = Arc::new(Mutex::new(Vec::new()));
        let owned = Arc::clone(&log);
        let backend = Arc::new(ProofreadModel::spawn(shared_pack(), move || {
            Ok(Recorder(Arc::clone(&owned)))
        })?);
        for (raw, discard) in [("one", false), ("two", true), ("three", false)] {
            let window = CorrectionWindow::with_system_clock(backend.clone());
            assert_eq!(
                window.apply(raw, &[], WritingProfile::Codex),
                (raw.to_owned(), CorrectionStatus::Ok)
            );
            if discard {
                window.discard();
                assert!(window.is_cancelled());
            }
        }
        let log = log.lock().unwrap_or_else(|err| err.into_inner());
        assert_eq!(*log, [warmup_prompt(), "one", "two", "forget", "three"]);
        Ok(())
    }

    #[test]
    fn validates_prompts_literals_and_truncation_and_records_usage() -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let system = correction_prompt();
        let terms = ["term".to_owned()];
        let input = user_message(WritingProfile::Terminal, &terms, "keep 42")?;
        let warmup_input = user_message(WritingProfile::default(), &[], warmup)?;
        let model = ProofreadModel::spawn(shared_pack(), move || {
            // Deliberately non-Send, like the native handle.
            let input = Rc::new(input.clone());
            let warmup_input = warmup_input.clone();
            let mut call = 0;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    assert_eq!(req.system, system);
                    assert!(ctl.deadline.is_some());
                    assert_eq!(req.max_tokens, 64);
                    call += 1;
                    let fixture = match call {
                        1 => {
                            assert_eq!(req.user, warmup_input);
                            warmup
                        }
                        2 => {
                            assert_eq!(req.user, *input);
                            " Keep 42. "
                        }
                        3 => "Keep 43.",
                        4 => return MockProofreader::new("x".repeat(64)).proofread(req, ctl),
                        5 => return Err(EngineError::ContextTooLong),
                        6 => return Err(EngineError::DeadlineExceeded),
                        _ => "",
                    };
                    MockProofreader::new(fixture).proofread(req, ctl)
                },
            ))
        })?;
        let sink = Arc::new(VecSink::new());
        let clock = Arc::new(ManualClock(AtomicBool::new(false)));
        let tracer = Tracer::new(TraceConfig::until(60), clock.clone(), sink.clone());
        let window =
            CorrectionWindow::new(Arc::new(model), clock, Some(Arc::new(tracer)), release());
        for (text, status) in [
            ("Keep 42.", CorrectionStatus::Ok),
            ("keep 42", CorrectionStatus::ProtectedValue),
            ("keep 42", CorrectionStatus::Incomplete),
            ("keep 42", CorrectionStatus::ContextTooLong),
            ("keep 42", CorrectionStatus::Incomplete),
            ("keep 42", CorrectionStatus::Invalid),
        ] {
            assert_eq!(
                window.apply_checked(None, "keep 42", &terms, WritingProfile::Terminal)?,
                (text.to_owned(), status)
            );
        }
        let events = sink.events()?;
        assert_eq!(events.len(), 6);
        assert_eq!(events[0]["input_tokens"], 3);
        assert_eq!(events[0]["budget"], 64);
        assert_eq!(events[0]["output_tokens"], 11);
        assert_eq!(events[2]["cause"], "output_budget");
        assert_eq!(events[2]["output_tokens"], 64);
        assert!(sink.lines().iter().all(|line| !line.contains("keep 42")));
        Ok(())
    }

    #[test]
    fn only_the_same_source_and_validated_answer_skip_a_second_scan() -> Result<(), Box<dyn Error>>
    {
        use crate::{
            progressive::BLOCK_VALIDATIONS,
            replacements::{Replacement, Replacements},
        };

        // A backend can wrap a resident model, change the input or edit its reply.
        struct Wrapped(ProofreadModel);
        impl ProofreadBackend for Wrapped {
            fn apply(
                &self,
                raw: &str,
                terms: &[String],
                profile: WritingProfile,
                ctx: &CorrectionContext<'_>,
            ) -> Result<(String, CorrectionStatus), ProofreadError> {
                let source = if raw == "item 43" { "item 42" } else { raw };
                let (mut text, status) = self.0.apply(source, terms, profile, ctx)?;
                assert_eq!((text.as_str(), status), ("Item 42.", CorrectionStatus::Ok));
                if raw == "edit 42" {
                    text = "Item 43.".to_owned();
                }
                Ok((text, status))
            }
        }

        let model = ProofreadModel::spawn(shared_pack(), || {
            let mut first = true;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    let reply = if std::mem::take(&mut first) {
                        warmup_prompt()
                    } else {
                        " Item 42. "
                    };
                    MockProofreader::new(reply).proofread(req, ctl)
                },
            ))
        })?;
        let replacements = Replacements::new(&[Replacement {
            heard: "tag".into(),
            written: "Tag".into(),
        }])?;
        let window = CorrectionWindow::with_system_clock(Arc::new(Wrapped(model)))
            .with_replacements(Arc::new(replacements));
        for (raw, text, status, scans) in [
            ("item 42", "Item 42.", CorrectionStatus::Ok, 1),
            ("Tag 42", "Tag 42", CorrectionStatus::ProtectedValue, 1),
            ("edit 42", "edit 42", CorrectionStatus::ProtectedValue, 2),
            ("item 43", "item 43", CorrectionStatus::ProtectedValue, 2),
        ] {
            let before = BLOCK_VALIDATIONS.get();
            assert_eq!(
                window.apply_checked(None, raw, &[], WritingProfile::Terminal)?,
                (text.to_owned(), status)
            );
            assert_eq!(BLOCK_VALIDATIONS.get() - before, scans, "{raw}");
        }
        Ok(())
    }

    #[test]
    fn recovery_never_waits_for_or_replays_a_dictation() -> Result<(), Box<dyn Error>> {
        struct Decoder;
        impl SegmentRecognizer for Decoder {
            fn decode(&mut self, _: &[u8], _: bool) -> Result<DecodedSegment, StreamError> {
                Ok(DecodedSegment::normal("during"))
            }
        }

        assert!(ProofreadModel::spawn(shared_pack(), || Ok(MockProofreader::new(""))).is_err());
        let (entered, blocked) = mpsc::sync_channel(1);
        let (resume, gate) = mpsc::sync_channel(1);
        let mut gate = Some(gate);
        let mut attempt = 0;
        let warmup = warmup_prompt();
        let expected = user_message(WritingProfile::Conversation, &[], "next")?;
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            attempt += 1;
            let expected = expected.clone();
            let mut first = true;
            let entered = entered.clone();
            let mut gate = if attempt == 2 { gate.take() } else { None };
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut first) {
                        if let Some(gate) = gate.take() {
                            entered.send(()).map_err(|_| EngineError::Cancelled)?;
                            gate.recv_timeout(Duration::from_secs(3))
                                .map_err(|_| EngineError::DeadlineExceeded)?;
                        }
                        return MockProofreader::new(warmup).proofread(req, ctl);
                    }
                    if attempt == 1 {
                        return Err(EngineError::NativeFailure(1));
                    }
                    assert_eq!(req.user, expected);
                    MockProofreader::new("Next.").proofread(req, ctl)
                },
            ))
        })?;
        let backend = Arc::new(backend);
        let window = CorrectionWindow::with_system_clock(backend.clone());
        assert_eq!(
            window.apply("previous", &["term".into()], WritingProfile::Codex),
            ("previous".to_owned(), CorrectionStatus::Unavailable)
        );
        blocked.recv_timeout(Duration::from_secs(3))?;
        assert!(!backend.prepare_session());
        assert_eq!(
            window.apply("during", &[], WritingProfile::Codex),
            ("during".to_owned(), CorrectionStatus::Unavailable)
        );
        let mut config = SessionConfig::new("recovering");
        config.correction = true;
        let mut events = Vec::new();
        let mut session = DictationSession::open(
            config,
            SessionResources {
                pack: Some(shared_pack()),
                profiles: &BTreeMap::new(),
                corrector: Some(backend.clone()),
                clock: Arc::new(SystemClock::new()),
                tracer: Arc::new(Tracer::disabled()),
                config: &Config::default(),
            },
            |_, _, _| Ok(Decoder),
            |event| events.push(event),
        )?;
        assert!(matches!(
            events.as_slice(),
            [SessionEvent::Opened {
                correction_ready: false,
                ..
            }]
        ));
        // The model becomes ready before release. This session still uses raw.
        resume.send(())?;
        wait_for(&backend, State::Ready);
        session.push_audio_chunk(&[1; FRAME_BYTES], true, None, |ev| events.push(ev))?;
        session.finish(None, |ev| events.push(ev))?;
        assert!(events.iter().any(|ev| matches!(ev, SessionEvent::Final {
            text, status: CorrectionStatus::Unavailable, early_jobs: 0, ..
        } if text == "during")));
        assert!(backend.prepare_session());
        assert_eq!(
            window.apply("next", &[], WritingProfile::Conversation),
            ("Next.".to_owned(), CorrectionStatus::Ok)
        );
        Ok(())
    }

    #[test]
    fn failed_warmups_are_retried_only_on_later_session_opens() -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let mut attempt = 0;
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            attempt += 1;
            let mut first = true;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut first) {
                        return match attempt {
                            2 => Err(EngineError::DeadlineExceeded),
                            3 => Err(EngineError::ContextTooLong),
                            _ => MockProofreader::new(warmup).proofread(req, ctl),
                        };
                    }
                    if attempt == 1 {
                        return Err(EngineError::InvalidOutput);
                    }
                    assert_eq!(attempt, 4);
                    MockProofreader::new("Fresh.").proofread(req, ctl)
                },
            ))
        })?;
        let backend = Arc::new(backend);
        let window = CorrectionWindow::with_system_clock(backend.clone());
        assert_eq!(
            window.apply("fault", &[], WritingProfile::Codex).1,
            CorrectionStatus::Unavailable
        );
        for error in [EngineError::DeadlineExceeded, EngineError::ContextTooLong] {
            wait_for(&backend, State::Failed(error));
            assert_eq!(
                window.apply("unsubmitted", &[], WritingProfile::Codex),
                ("unsubmitted".to_owned(), CorrectionStatus::Unavailable)
            );
            assert_eq!(
                backend.coordinator.lock().availability,
                State::Failed(error)
            );
            assert!(!backend.prepare_session());
        }
        wait_for(&backend, State::Ready);
        assert!(backend.prepare_session());
        assert_eq!(
            window.apply("fresh", &[], WritingProfile::Codex),
            ("Fresh.".to_owned(), CorrectionStatus::Ok)
        );
        Ok(())
    }

    struct ManualClock(AtomicBool);

    impl TraceClock for ManualClock {
        fn now_epoch_secs(&self) -> f64 {
            self.now().as_secs_f64()
        }

        fn now_monotonic(&self) -> Duration {
            self.now()
        }
    }

    impl Clock for ManualClock {
        fn now(&self) -> Duration {
            if self.0.load(Ordering::Relaxed) {
                release()
            } else {
                Duration::ZERO
            }
        }
    }

    #[test]
    fn in_flight_stop_waits_for_the_engine_and_discards_late_success() -> Result<(), Box<dyn Error>>
    {
        for reason in [
            StopReason::Deadline,
            StopReason::Superseded,
            StopReason::Cancelled,
        ] {
            let (start_tx, started) = mpsc::sync_channel(1);
            let (stop_tx, stopped) = mpsc::sync_channel(1);
            let warmup = warmup_prompt();
            let model = ProofreadModel::spawn(shared_pack(), move || {
                let start_tx = start_tx.clone();
                let stop_tx = stop_tx.clone();
                let mut call = 0;
                Ok(Script(
                    move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                        call += 1;
                        match call {
                            1 => MockProofreader::new(warmup).proofread(req, ctl),
                            2 => {
                                let stop = ctl.cancelled.ok_or(EngineError::InvalidOutput)?;
                                start_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                                let guard = Instant::now() + Duration::from_secs(3);
                                while !stop() && Instant::now() < guard {
                                    thread::yield_now();
                                }
                                assert!(stop(), "the active engine never received cancellation");
                                stop_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                                MockProofreader::new("late").proofread(req, Control::default())
                            }
                            _ => MockProofreader::new("Fresh.").proofread(req, ctl),
                        }
                    },
                ))
            })?;
            let model = Arc::new(model);
            let clock = Arc::new(ManualClock(AtomicBool::new(false)));
            let window = CorrectionWindow::new(model.clone(), clock.clone(), None, release());
            let discard = Arc::new(AtomicBool::new(false));
            thread::scope(|scope| -> Result<(), Box<dyn Error>> {
                let active = &window;
                let flag = discard.clone();
                let call = scope.spawn(move || {
                    let result =
                        active.apply_checked(Some(flag), "raw", &[], WritingProfile::Codex);
                    assert!(stopped.try_recv().is_ok(), "returned before native stop");
                    result
                });
                started.recv_timeout(Duration::from_secs(3))?;
                match reason {
                    StopReason::Deadline => {
                        window.release();
                        clock.0.store(true, Ordering::Relaxed);
                    }
                    StopReason::Superseded => discard.store(true, Ordering::Release),
                    StopReason::Cancelled => window.cancel(),
                }
                assert_eq!(
                    call.join().map_err(|_| "caller panicked")??,
                    ("raw".to_owned(), CorrectionStatus::Incomplete),
                );
                Ok(())
            })?;
            let next = CorrectionWindow::with_system_clock(model);
            assert_eq!(
                next.apply("fresh", &[], WritingProfile::Codex),
                ("Fresh.".to_owned(), CorrectionStatus::Ok)
            );
        }
        Ok(())
    }

    #[test]
    fn native_failure_transitions_to_recovering_and_drop_cancels_recovery_warmup()
    -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (observed_tx, observed_rx) = mpsc::sync_channel(1);
        let mut attempt = 0;
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            attempt += 1;
            let mut first = true;
            let entered_tx = entered_tx.clone();
            let observed_tx = observed_tx.clone();
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut first) {
                        if attempt == 2 {
                            let stop = ctl.cancelled.ok_or(EngineError::InvalidOutput)?;
                            entered_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                            let guard = Instant::now() + Duration::from_secs(3);
                            while !stop() && Instant::now() < guard {
                                thread::yield_now();
                            }
                            assert!(stop(), "recovery warmup never received close cancellation");
                            observed_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                            return Err(EngineError::Cancelled);
                        }
                        return MockProofreader::new(warmup).proofread(req, ctl);
                    }
                    Err(EngineError::NativeFailure(42))
                },
            ))
        })?;
        let backend = Arc::new(backend);
        let window = CorrectionWindow::with_system_clock(backend.clone());
        assert_eq!(
            window.apply("trigger", &[], WritingProfile::Codex),
            ("trigger".to_owned(), CorrectionStatus::Unavailable)
        );
        entered_rx.recv_timeout(Duration::from_secs(3))?;
        assert_eq!(backend.coordinator.lock().availability, State::Recovering);
        // Drop the last reference while recovery warmup is active. Drop must
        // signal Control.cancelled promptly instead of stalling for the recovery limit.
        drop(window);
        let start = Instant::now();
        drop(backend);
        assert!(start.elapsed() < Duration::from_secs(3));
        observed_rx.try_recv()?;
        Ok(())
    }

    #[test]
    fn startup_cancel_aborts_initial_proofreader_warmup() -> Result<(), Box<dyn Error>> {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let pack = shared_pack();
        thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let spawn_thread = scope.spawn(move || {
                ProofreadModel::spawn_controlled(
                    pack,
                    Proofreading::default(),
                    Some(cancel_worker),
                    None,
                    move || {
                        let entered_tx = entered_tx.clone();
                        Ok(Script(
                            move |_req: ProofreadRequest<'_>, ctl: Control<'_>| {
                                let stop = ctl.cancelled.ok_or(EngineError::InvalidOutput)?;
                                entered_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                                let guard = Instant::now() + Duration::from_secs(3);
                                while !stop() && Instant::now() < guard {
                                    thread::yield_now();
                                }
                                assert!(stop(), "startup warmup never observed cancellation");
                                Err(EngineError::Cancelled)
                            },
                        ))
                    },
                )
            });
            entered_rx.recv_timeout(Duration::from_secs(3))?;
            let start = Instant::now();
            cancel.store(true, Ordering::Release);
            let outcome = spawn_thread.join().map_err(|_| "spawn thread panicked")?;
            assert!(outcome.is_err());
            assert!(start.elapsed() < Duration::from_secs(3));
            Ok(())
        })
    }

    #[test]
    fn startup_deadline_measures_warmup_after_open_and_clamps_tight_bounds()
    -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let pack = shared_pack();

        // 1. A 600 s startup deadline must not be pre-clamped against request_limit()
        //    before open() runs; warmup's request_limit() starts after open() returns.
        let before_open = Instant::now();
        let overall = before_open + Duration::from_secs(600);
        let (recorded_tx, recorded_rx) = mpsc::sync_channel(1);
        let backend = ProofreadModel::spawn_controlled(
            Arc::clone(&pack),
            Proofreading::default(),
            None,
            Some(overall),
            move || {
                thread::sleep(Duration::from_millis(20));
                let after_open = Instant::now();
                let recorded_tx = recorded_tx.clone();
                Ok(Script(
                    move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                        let deadline = ctl.deadline.ok_or(EngineError::InvalidOutput)?;
                        let _ = recorded_tx.send((after_open, deadline));
                        MockProofreader::new(warmup).proofread(req, ctl)
                    },
                ))
            },
        )?;
        let (after_open, warmup_deadline) = recorded_rx.recv_timeout(Duration::from_secs(3))?;
        assert!(
            warmup_deadline > before_open + request_limit(),
            "warmup deadline was clamped before open() finished"
        );
        assert!(warmup_deadline >= after_open + request_limit());
        assert!(warmup_deadline <= overall);
        drop(backend);

        // 2. A tight startup deadline clamps the warmup deadline.
        let tight = Instant::now() + Duration::from_secs(2);
        let (tight_tx, tight_rx) = mpsc::sync_channel(1);
        let backend = ProofreadModel::spawn_controlled(
            Arc::clone(&pack),
            Proofreading::default(),
            None,
            Some(tight),
            move || {
                let tight_tx = tight_tx.clone();
                Ok(Script(
                    move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                        let deadline = ctl.deadline.ok_or(EngineError::InvalidOutput)?;
                        let _ = tight_tx.send(deadline);
                        MockProofreader::new(warmup).proofread(req, ctl)
                    },
                ))
            },
        )?;
        let observed = tight_rx.recv_timeout(Duration::from_secs(3))?;
        assert!(observed <= tight);
        drop(backend);

        // 3. An already-expired startup deadline rejects before open() runs.
        let opened = Arc::new(AtomicBool::new(false));
        let opened_worker = Arc::clone(&opened);
        let expired = ProofreadModel::spawn_controlled(
            pack,
            Proofreading::default(),
            None,
            Some(Instant::now()),
            move || -> Result<MockProofreader, EngineError> {
                opened_worker.store(true, Ordering::Release);
                Ok(MockProofreader::new(warmup))
            },
        );
        assert!(expired.is_err());
        assert!(!opened.load(Ordering::Acquire));
        Ok(())
    }

    #[test]
    fn waiting_caller_hands_off_promptly_on_job_completion() -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let (started_first_tx, started_first_rx) = mpsc::sync_channel(1);
        let (release_first_tx, release_first_rx) = mpsc::sync_channel(1);
        let (started_second_tx, started_second_rx) = mpsc::sync_channel(1);
        let mut release_first_rx = Some(release_first_rx);
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            let started_first_tx = started_first_tx.clone();
            let started_second_tx = started_second_tx.clone();
            let release_first_rx = release_first_rx.take();
            let mut first_call = true;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut first_call) {
                        return MockProofreader::new(warmup).proofread(req, ctl);
                    }
                    if req.user.contains("first") {
                        started_first_tx
                            .send(())
                            .map_err(|_| EngineError::Cancelled)?;
                        if let Some(rx) = &release_first_rx {
                            rx.recv_timeout(Duration::from_secs(3))
                                .map_err(|_| EngineError::DeadlineExceeded)?;
                        }
                        return MockProofreader::new("First.").proofread(req, ctl);
                    }
                    started_second_tx
                        .send(())
                        .map_err(|_| EngineError::Cancelled)?;
                    MockProofreader::new("Second.").proofread(req, ctl)
                },
            ))
        })?;
        // A 5 s poll timeout ensures a missing condvar notify reliably stalls past 1 s.
        backend.set_wait_poll(Duration::from_secs(5));
        let backend = Arc::new(backend);
        for _ in 0..2 {
            let w1 = CorrectionWindow::with_system_clock(backend.clone());
            let w2 = CorrectionWindow::with_system_clock(backend.clone());
            thread::scope(|scope| -> Result<(), Box<dyn Error>> {
                let t1 = scope.spawn(move || w1.apply("first", &[], WritingProfile::Codex));
                started_first_rx.recv_timeout(Duration::from_secs(3))?;
                let t2 = scope.spawn(move || w2.apply("second", &[], WritingProfile::Codex));
                backend.coordinator.wait_for_waiter();
                let t0 = Instant::now();
                release_first_tx.send(())?;
                started_second_rx.recv_timeout(Duration::from_secs(3))?;
                let elapsed = t0.elapsed();
                assert!(
                    elapsed < Duration::from_secs(1),
                    "back-to-back handoff stalled instead of waking on completion: {elapsed:?}"
                );
                assert_eq!(
                    t1.join().map_err(|_| "first caller panicked")?,
                    ("First.".to_owned(), CorrectionStatus::Ok)
                );
                assert_eq!(
                    t2.join().map_err(|_| "second caller panicked")?,
                    ("Second.".to_owned(), CorrectionStatus::Ok)
                );
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn waiting_caller_wakes_promptly_on_recovery_and_owner_exit() -> Result<(), Box<dyn Error>> {
        let warmup = warmup_prompt();
        let (started_fault_tx, started_fault_rx) = mpsc::sync_channel(1);
        let (release_fault_tx, release_fault_rx) = mpsc::sync_channel(1);
        let (recovery_entered_tx, recovery_entered_rx) = mpsc::sync_channel(1);
        let (release_recovery_tx, release_recovery_rx) = mpsc::sync_channel(1);
        let release_fault_rx = Arc::new(Mutex::new(release_fault_rx));
        let release_recovery_rx = Arc::new(Mutex::new(release_recovery_rx));
        let mut attempt = 0usize;
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            attempt += 1;
            let started_fault_tx = started_fault_tx.clone();
            let recovery_entered_tx = recovery_entered_tx.clone();
            let release_fault_rx = Arc::clone(&release_fault_rx);
            let release_recovery_rx = Arc::clone(&release_recovery_rx);
            let mut is_warmup = true;
            let current_attempt = attempt;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut is_warmup) {
                        if current_attempt > 1 {
                            recovery_entered_tx
                                .send(())
                                .map_err(|_| EngineError::Cancelled)?;
                            let rx = release_recovery_rx
                                .lock()
                                .unwrap_or_else(|err| err.into_inner());
                            rx.recv_timeout(Duration::from_secs(3))
                                .map_err(|_| EngineError::DeadlineExceeded)?;
                        }
                        return MockProofreader::new(warmup).proofread(req, ctl);
                    }
                    started_fault_tx
                        .send(())
                        .map_err(|_| EngineError::Cancelled)?;
                    let rx = release_fault_rx
                        .lock()
                        .unwrap_or_else(|err| err.into_inner());
                    rx.recv_timeout(Duration::from_secs(3))
                        .map_err(|_| EngineError::DeadlineExceeded)?;
                    Err(EngineError::NativeFailure(7))
                },
            ))
        })?;
        backend.set_wait_poll(Duration::from_secs(5));
        let backend = Arc::new(backend);
        for _ in 0..2 {
            let w1 = CorrectionWindow::with_system_clock(backend.clone());
            let w2 = CorrectionWindow::with_system_clock(backend.clone());
            thread::scope(|scope| -> Result<(), Box<dyn Error>> {
                let t1 = scope.spawn(move || w1.apply("fault", &[], WritingProfile::Codex));
                started_fault_rx.recv_timeout(Duration::from_secs(3))?;
                let t2 = scope.spawn(move || w2.apply("waiting", &[], WritingProfile::Codex));
                backend.coordinator.wait_for_waiter();
                let t0 = Instant::now();
                release_fault_tx.send(())?;
                // Waiting caller must wake and fail immediately while recovery is still blocked.
                assert_eq!(
                    t2.join().map_err(|_| "waiting caller panicked")?,
                    ("waiting".to_owned(), CorrectionStatus::Unavailable)
                );
                let elapsed = t0.elapsed();
                assert!(
                    elapsed < Duration::from_secs(1),
                    "waiting caller stalled instead of waking on recovery: {elapsed:?}"
                );
                recovery_entered_rx.recv_timeout(Duration::from_secs(3))?;
                release_recovery_tx.send(())?;
                assert_eq!(
                    t1.join().map_err(|_| "fault caller panicked")?,
                    ("fault".to_owned(), CorrectionStatus::Unavailable)
                );
                wait_for(&backend, State::Ready);
                Ok(())
            })?;
        }
        drop(backend);

        // Verify waiting caller also wakes promptly if the owner thread exits/panics.
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let mut release_rx = Some(release_rx);
        let backend = ProofreadModel::spawn(shared_pack(), move || {
            let started_tx = started_tx.clone();
            let release_rx = release_rx.take();
            let mut is_warmup = true;
            Ok(Script(
                move |req: ProofreadRequest<'_>, ctl: Control<'_>| {
                    if std::mem::take(&mut is_warmup) {
                        return MockProofreader::new(warmup).proofread(req, ctl);
                    }
                    started_tx.send(()).map_err(|_| EngineError::Cancelled)?;
                    if let Some(rx) = &release_rx {
                        let _ = rx.recv_timeout(Duration::from_secs(3));
                    }
                    std::panic::resume_unwind(Box::new("simulated owner panic"));
                },
            ))
        })?;
        backend.set_wait_poll(Duration::from_secs(5));
        let backend = Arc::new(backend);
        let w1 = CorrectionWindow::with_system_clock(backend.clone());
        let w2 = CorrectionWindow::with_system_clock(backend.clone());
        thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let t1 = scope.spawn(move || w1.apply("boom", &[], WritingProfile::Codex));
            started_rx.recv_timeout(Duration::from_secs(3))?;
            let t2 = scope.spawn(move || w2.apply("waiting", &[], WritingProfile::Codex));
            backend.coordinator.wait_for_waiter();
            let t0 = Instant::now();
            release_tx.send(())?;
            assert_eq!(
                t2.join().map_err(|_| "waiting caller panicked")?,
                ("waiting".to_owned(), CorrectionStatus::Unavailable)
            );
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_secs(1),
                "waiting caller stalled after owner panic: {elapsed:?}"
            );
            assert_eq!(
                t1.join().map_err(|_| "first caller panicked")?,
                ("boom".to_owned(), CorrectionStatus::Unavailable)
            );
            Ok(())
        })?;
        Ok(())
    }
}
