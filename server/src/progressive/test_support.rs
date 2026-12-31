//! Shortcuts for tests that need a session or a proofreader with default tuning.

use std::{collections::BTreeMap, sync::Arc};

use super::{
    Clock, CorrectionWindow, DictationSession, ProofreadBackend, Proofreader, SessionConfig,
    SessionError, SessionEvent, SessionResources,
};
use crate::{
    config::Config,
    diagnostics::Tracer,
    prompts::{TranscriptionMode, WritingProfile},
    streaming::SegmentRecognizer,
};

pub(crate) type Profiles = BTreeMap<WritingProfile, Vec<String>>;

/// Open a session with the built-in French pack and the default tuning.
pub(crate) fn open_session<R, F>(
    request: SessionConfig,
    profiles: &Profiles,
    make_decoder: F,
    corrector: Option<Arc<dyn ProofreadBackend>>,
    clock: Arc<dyn Clock>,
    tracer: Arc<Tracer>,
    emit: impl FnMut(SessionEvent),
) -> Result<DictationSession<R>, SessionError>
where
    R: SegmentRecognizer,
    F: FnOnce(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
{
    DictationSession::open(
        request,
        SessionResources {
            pack: Some(crate::language::french()),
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

/// A progressive proofreader over `backend` with the built-in French pack.
pub(crate) fn proofreader(
    backend: Arc<dyn ProofreadBackend>,
    terms: Vec<String>,
    profile: WritingProfile,
) -> Result<Proofreader, SessionError> {
    Proofreader::new(
        Arc::new(CorrectionWindow::with_system_clock(backend)),
        terms,
        profile,
        crate::language::french(),
    )
}
