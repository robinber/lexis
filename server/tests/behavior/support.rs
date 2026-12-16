//! Deterministic doubles shared by the behaviour tests.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use lexis_server::{
    config::{Config, Proofreading},
    diagnostics::{TraceClock, Tracer},
    language::{self, LanguagePack},
    progressive::{
        Clock, CorrectionContext, CorrectionStatus, CorrectionWindow, DictationSession,
        ProofreadBackend, ProofreadError, Proofreader, SessionConfig, SessionError, SessionEvent,
        SessionResources,
    },
    prompts::{TranscriptionMode, WritingProfile},
    streaming::{DecodedSegment, Policy, SegmentRecognizer, Segmenter, StreamError},
};

/// The built-in French pack, used here as one arbitrary valid pack.
pub(crate) fn french() -> Arc<LanguagePack> {
    language::builtin("fr")
        .expect("valid embedded pack")
        .expect("embedded French pack")
}

pub(crate) fn release() -> Duration {
    Proofreading::default().release()
}

/// The default bounds with the shorter of the two default pauses.
pub(crate) fn pause_segmenter() -> Result<Segmenter, StreamError> {
    Segmenter::new(Policy::Pause, 3700, 9000, 240, 115.0)
}

/// Open a session with the French pack and the default tuning.
pub(crate) fn open_session<R, F>(
    request: SessionConfig,
    profiles: &BTreeMap<WritingProfile, Vec<String>>,
    make_decoder: F,
    corrector: Option<Arc<dyn ProofreadBackend>>,
    clock: Arc<dyn Clock>,
    tracer: Arc<Tracer>,
    emit: impl FnMut(SessionEvent),
) -> Result<DictationSession<R>, SessionError>
where
    R: SegmentRecognizer,
    F: FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
{
    DictationSession::open(
        request,
        SessionResources {
            pack: Some(french()),
            profiles,
            corrector,
            clock,
            tracer,
            config: &Config::default(),
        },
        make_decoder,
        emit,
    )
}

/// A progressive proofreader over `backend` with the French pack.
pub(crate) fn proofreader(backend: Arc<dyn ProofreadBackend>) -> Result<Proofreader, SessionError> {
    Proofreader::new(
        Arc::new(CorrectionWindow::with_system_clock(backend)),
        Vec::new(),
        WritingProfile::default(),
        french(),
    )
}

pub(crate) fn pcm_samples(value: i16, count: usize) -> Vec<u8> {
    let bytes = value.to_le_bytes();
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
    out
}

pub(crate) fn chunk_pcm(pcm: &[u8], sizes: &[usize]) -> Vec<Result<(Vec<u8>, bool), StreamError>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < pcm.len() {
        let size = sizes[pos % sizes.len()];
        let end = (pos + size).min(pcm.len());
        out.push(Ok((pcm[pos..end].to_vec(), true)));
        pos = end;
    }
    out
}

pub(crate) struct FnRecognizer<F>(pub(crate) F);

impl<F> SegmentRecognizer for FnRecognizer<F>
where
    F: FnMut(&[u8], bool) -> Result<DecodedSegment, StreamError>,
{
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError> {
        (self.0)(pcm, final_decode)
    }
}

pub(crate) struct FnBackend<F>(pub(crate) F);

impl<F> ProofreadBackend for FnBackend<F>
where
    F: Fn(
            &str,
            &[String],
            WritingProfile,
            &CorrectionContext<'_>,
        ) -> Result<(String, CorrectionStatus), ProofreadError>
        + Send
        + Sync,
{
    fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        (self.0)(raw, terms, profile, ctx)
    }
}

pub(crate) struct ManualClock {
    epoch_ms: AtomicU64,
    mono_ms: AtomicU64,
}

impl ManualClock {
    pub(crate) fn new(epoch_secs: u64, mono_ms: u64) -> Self {
        Self {
            epoch_ms: AtomicU64::new(epoch_secs * 1000),
            mono_ms: AtomicU64::new(mono_ms),
        }
    }

    pub(crate) fn set_mono_ms(&self, ms: u64) {
        self.mono_ms.store(ms, Ordering::Release);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        Duration::from_millis(self.mono_ms.load(Ordering::Acquire))
    }
}

impl TraceClock for ManualClock {
    fn now_epoch_secs(&self) -> f64 {
        self.epoch_ms.load(Ordering::Acquire) as f64 / 1000.0
    }

    fn now_monotonic(&self) -> Duration {
        self.now()
    }
}

pub(crate) struct Signal {
    state: Mutex<bool>,
    cvar: Condvar,
}

impl Signal {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn set(&self) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = true;
        self.cvar.notify_all();
    }

    pub(crate) fn is_set(&self) -> bool {
        match self.state.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        }
    }

    pub(crate) fn wait(&self, timeout: Duration) -> bool {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if *guard {
            return true;
        }
        match self.cvar.wait_timeout_while(guard, timeout, |flag| !*flag) {
            Ok((g, _)) => *g,
            Err(p) => *p.into_inner().0,
        }
    }
}
