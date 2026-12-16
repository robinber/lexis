use std::fmt;

use crate::{Control, EngineError, control::Run};

/// Transcription style requested from the speech model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Apply the model's speech cleanup.
    Clean,
    /// Preserve spoken wording.
    Verbatim,
}

/// One complete audio segment. Dictionary and draft data are never implicit.
#[derive(Clone, Copy)]
pub struct AsrRequest<'a> {
    /// Mono, 16 kHz, finite samples in [-1, 1], up to 35 seconds.
    pub pcm: &'a [f32],
    /// Writing context prepared by the caller, or an empty string.
    pub context: &'a str,
    /// Model language code, or `unklang` for language identification.
    pub language: &'a str,
    /// Speech cleanup policy.
    pub mode: Mode,
    /// Optional speculation from this session, capped at the generation budget.
    pub draft: &'a [u32],
    /// Maximum generated tokens, including EOS (1–96).
    pub max_tokens: usize,
}

impl fmt::Debug for AsrRequest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrRequest")
            .field("samples", &self.pcm.len())
            .field("mode", &self.mode)
            .field("draft_len", &self.draft.len())
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

impl AsrRequest<'_> {
    fn validated(mut self) -> Result<Self, EngineError> {
        if !(1..=560_000).contains(&self.pcm.len())
            || self.pcm.iter().any(|sample| !(-1.0..=1.0).contains(sample))
        {
            return Err(EngineError::InvalidInput("PCM"));
        }
        validate_prompt(self.context, self.language, self.max_tokens)?;
        self.draft = self.draft.get(..self.max_tokens).unwrap_or(self.draft);
        if self.draft.iter().any(|&id| i32::try_from(id).is_err()) {
            return Err(EngineError::InvalidInput("draft"));
        }
        Ok(self)
    }
}

const MAX_CONTEXT_BYTES: usize = 64 * 1024;

fn validate_prompt(context: &str, language: &str, max_tokens: usize) -> Result<(), EngineError> {
    if !(1..=96).contains(&max_tokens) {
        return Err(EngineError::InvalidInput("token budget"));
    }
    if language != "unklang"
        && (language == "pnc"
            || !(2..=3).contains(&language.len())
            || !language.bytes().all(|b| b.is_ascii_lowercase()))
    {
        return Err(EngineError::InvalidInput("language"));
    }
    if context.len() > MAX_CONTEXT_BYTES {
        return Err(EngineError::ContextTooLong);
    }
    if context.contains('\0') {
        return Err(EngineError::InvalidInput("context"));
    }
    Ok(())
}

/// Owned output. The caller decides whether a truncated segment needs a retry.
#[derive(Clone, Eq, PartialEq)]
pub struct AsrOutput {
    /// Transcript, excluding special tokens.
    pub text: String,
    /// Generated tokens, including EOS if reached.
    pub tokens: Vec<u32>,
    /// Decoder prompt tokens, including the writing context.
    pub prefix: Vec<u32>,
    /// Whether generation reached the end token.
    pub eos: bool,
    /// Number of leading draft tokens confirmed by the decoder.
    pub verified: usize,
    /// Number of stale speculative cache entries removed.
    pub cropped: usize,
    /// Whether this session reused the exact PCM encoder features.
    pub cache_hit: bool,
}

impl fmt::Debug for AsrOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrOutput")
            .field("token_count", &self.tokens.len())
            .field("prefix_len", &self.prefix.len())
            .field("eos", &self.eos)
            .field("verified", &self.verified)
            .field("cropped", &self.cropped)
            .field("cache_hit", &self.cache_hit)
            .finish_non_exhaustive()
    }
}

/// A synchronous speech recognizer. Use on a dedicated engine thread.
pub trait AsrEngine {
    /// Decode one segment using only the supplied prompt and draft.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid inputs, exhausted context, interrupted
    /// generation, failure of the engine, or a previously failed session.
    fn transcribe(
        &mut self,
        request: AsrRequest<'_>,
        control: Control<'_>,
    ) -> Result<AsrOutput, EngineError>;
}

// Keep unscoped access to cache-bearing handles private.
trait Backend {
    fn reset(&mut self) -> Result<(), EngineError>;
    fn decode(&mut self, request: AsrRequest<'_>, run: &Run<'_>) -> Result<AsrOutput, EngineError>;
}

impl<B: Backend> AsrEngine for B {
    fn transcribe(
        &mut self,
        request: AsrRequest<'_>,
        control: Control<'_>,
    ) -> Result<AsrOutput, EngineError> {
        let mut session = AsrSession::open(self)?;
        let result = session.transcribe(request, control)?;
        session.close()?;
        Ok(result)
    }
}

/// Exclusive encoder-cache scope. Drop or close on disconnect, cancellation
/// or end of dictation. A failed operation permanently closes this scope.
pub struct AsrSession<'a> {
    backend: Option<&'a mut dyn Backend>,
}

impl fmt::Debug for AsrSession<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrSession")
            .field("active", &self.backend.is_some())
            .finish()
    }
}

impl<'a> AsrSession<'a> {
    fn open(backend: &'a mut dyn Backend) -> Result<Self, EngineError> {
        // Do not rely on a previous owner's Drop running or succeeding.
        backend.reset()?;
        Ok(Self {
            backend: Some(backend),
        })
    }

    fn clear(&mut self) -> Result<(), EngineError> {
        self.backend.take().map_or(Ok(()), Backend::reset)
    }

    /// Recheck the session before delivering an externally cached preview.
    ///
    /// # Errors
    ///
    /// A closed session cannot deliver results. A stop request permanently
    /// closes this session, just as it would during transcription.
    pub fn check_active(&mut self, control: Control<'_>) -> Result<(), EngineError> {
        if self.backend.is_none() {
            return Err(EngineError::SessionClosed);
        }
        if let Err(error) = Run::start(control) {
            let _ = self.clear();
            return Err(error);
        }
        Ok(())
    }

    /// Discard this session's encoder and decoder state immediately.
    ///
    /// # Errors
    ///
    /// Returns the native reset error if cleanup fails.
    pub fn close(mut self) -> Result<(), EngineError> {
        self.clear()
    }
}

impl AsrEngine for AsrSession<'_> {
    fn transcribe(
        &mut self,
        request: AsrRequest<'_>,
        control: Control<'_>,
    ) -> Result<AsrOutput, EngineError> {
        let backend = self
            .backend
            .as_deref_mut()
            .ok_or(EngineError::SessionClosed)?;
        let result = (|| {
            let run = Run::start(control)?;
            let request = request.validated()?;
            let output = match backend.decode(request, &run) {
                Ok(output) => output,
                Err(err @ (EngineError::Cancelled | EngineError::DeadlineExceeded)) => {
                    return Err(run.latched().unwrap_or(err));
                }
                Err(err) => return Err(err),
            };
            run.check()?;
            Ok(output)
        })();
        if result.is_err() {
            // Preserve the original failure. The next open requires a fresh reset.
            let _ = self.clear();
        }
        result
    }
}

impl Drop for AsrSession<'_> {
    fn drop(&mut self) {
        // Best effort on abandonment. Use close() to observe reset errors.
        let _ = self.clear();
    }
}

/// A deterministic CPU double for streaming tests. The configured fixture
/// uses one token per Unicode scalar (code point + 1), with zero for EOS.
/// It performs no recognition and never learns from a previous request.
#[cfg(any(test, feature = "test-support"))]
pub struct MockAsr {
    fixture: String,
    pcm: Vec<f32>,
}

#[cfg(any(test, feature = "test-support"))]
impl fmt::Debug for MockAsr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockAsr").finish_non_exhaustive()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl MockAsr {
    /// Configure an explicit synthetic response.
    #[must_use]
    pub fn new(fixture: impl Into<String>) -> Self {
        Self {
            fixture: fixture.into(),
            pcm: Vec::new(),
        }
    }

    /// Start a fresh cache scope for one simulated dictation.
    ///
    /// # Errors
    ///
    /// The mock reset always succeeds.
    pub fn session(&mut self) -> Result<AsrSession<'_>, EngineError> {
        AsrSession::open(self)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Backend for MockAsr {
    fn reset(&mut self) -> Result<(), EngineError> {
        self.pcm = Vec::new();
        Ok(())
    }

    fn decode(&mut self, request: AsrRequest<'_>, run: &Run<'_>) -> Result<AsrOutput, EngineError> {
        let cache_hit = self.pcm.len() == request.pcm.len()
            && self
                .pcm
                .iter()
                .zip(request.pcm)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !cache_hit {
            self.pcm = request.pcm.to_vec();
        }
        let mut tokens = Vec::new();
        let mut text = String::new();
        let mut chars = self.fixture.chars();
        for _ in 0..request.max_tokens {
            run.check()?;
            let Some(ch) = chars.next() else {
                tokens.push(0);
                break;
            };
            tokens.push(u32::from(ch) + 1);
            text.push(ch);
        }
        let verified = tokens
            .iter()
            .zip(request.draft)
            .take_while(|(a, b)| a == b)
            .count();
        Ok(AsrOutput {
            text,
            eos: tokens.last() == Some(&0),
            tokens,
            prefix: request
                .context
                .chars()
                .map(|ch| u32::from(ch) + 1)
                .collect(),
            verified,
            cropped: if self.fixture.chars().nth(verified).is_some()
                && verified + 1 < request.max_tokens
            {
                request.draft.len().saturating_sub(verified + 1)
            } else {
                0
            },
            cache_hit,
        })
    }
}

/// Resident Cohere decoder, audio encoder, and optional GGUF LoRA adapter.
/// The owner thread must also run inference and release the model.
#[cfg(feature = "native-gpu")]
#[derive(Debug)]
pub struct Cohere {
    handle: crate::ffi::CohereHandle,
    has_adapter: bool,
}

#[cfg(feature = "native-gpu")]
impl Cohere {
    /// Load the GGUF decoder, audio projector and an optional adapter at scale 1.
    ///
    /// # Errors
    ///
    /// Returns an error if the paths are invalid or model loading fails.
    pub fn load(
        model: &std::path::Path,
        mmproj: &std::path::Path,
        adapter: Option<&std::path::Path>,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            handle: crate::ffi::CohereHandle::load(model, mmproj, adapter)?,
            has_adapter: adapter.is_some(),
        })
    }

    /// Validate the actual decoder prefix and context budget without running
    /// the audio encoder or changing the model's caches.
    ///
    /// # Errors
    ///
    /// Rejects invalid languages, reserved control tokens and invalid budgets.
    /// Returns [`EngineError::ContextTooLong`] for a prefix that cannot fit.
    pub fn validate_context(
        &mut self,
        context: &str,
        mode: Mode,
        language: &str,
        max_tokens: usize,
    ) -> Result<(), EngineError> {
        validate_prompt(context, language, max_tokens)?;
        self.handle
            .validate_context(context, mode, language, max_tokens)
    }

    /// Change adapter weight between sessions. Zero selects the base model.
    ///
    /// # Errors
    ///
    /// Rejects non-finite scales and nonzero scales without an adapter.
    /// Propagates native reset and scaling failures.
    pub fn set_adapter_scale(&mut self, scale: f32) -> Result<(), EngineError> {
        if !scale.is_finite() || (!self.has_adapter && scale != 0.0) {
            return Err(EngineError::InvalidInput("adapter scale"));
        }
        self.handle.scale(scale)
    }

    /// Open a new dictation. Direct `transcribe` calls instead use one fresh
    /// session per call, without encoder reuse.
    ///
    /// # Errors
    ///
    /// Returns an error if the prior engine state cannot be cleared.
    pub fn session(&mut self) -> Result<AsrSession<'_>, EngineError> {
        AsrSession::open(self)
    }
}

#[cfg(feature = "native-gpu")]
impl Backend for Cohere {
    fn reset(&mut self) -> Result<(), EngineError> {
        self.handle.reset()
    }

    fn decode(&mut self, request: AsrRequest<'_>, run: &Run<'_>) -> Result<AsrOutput, EngineError> {
        self.handle.decode(request, run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::{Duration, Instant},
    };

    fn wait_past(deadline: Instant) {
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(remaining.min(Duration::from_millis(2)));
        }
    }

    struct ScriptBackend<F> {
        resets: usize,
        decode: F,
    }

    impl<F> ScriptBackend<F>
    where
        F: FnMut(AsrRequest<'_>, &Run<'_>) -> Result<AsrOutput, EngineError>,
    {
        fn new(decode: F) -> Self {
            Self { resets: 0, decode }
        }
    }

    impl<F> Backend for ScriptBackend<F>
    where
        F: FnMut(AsrRequest<'_>, &Run<'_>) -> Result<AsrOutput, EngineError>,
    {
        fn reset(&mut self) -> Result<(), EngineError> {
            self.resets += 1;
            Ok(())
        }

        fn decode(
            &mut self,
            request: AsrRequest<'_>,
            run: &Run<'_>,
        ) -> Result<AsrOutput, EngineError> {
            (self.decode)(request, run)
        }
    }

    fn sample_output() -> AsrOutput {
        AsrOutput {
            text: "ok".to_owned(),
            tokens: vec![1, 0],
            prefix: vec![],
            eos: true,
            verified: 0,
            cropped: 0,
            cache_hit: false,
        }
    }

    fn request() -> AsrRequest<'static> {
        AsrRequest {
            pcm: &[0.0, 0.125],
            context: "",
            language: "unklang",
            mode: Mode::Clean,
            draft: &[],
            max_tokens: 96,
        }
    }

    #[test]
    fn exact_pcm_cache_is_local_to_a_session_and_independent_of_context() -> Result<(), EngineError>
    {
        let control = Control::default();
        let mut engine = MockAsr::new("x");
        let mut session = engine.session()?;
        let initial = session.transcribe(request(), control)?;
        assert!(!initial.cache_hit);
        let changed = session.transcribe(
            AsrRequest {
                context: "v1",
                ..request()
            },
            control,
        )?;
        assert!(changed.cache_hit);
        assert_ne!(initial.prefix, changed.prefix);
        let distinct = AsrRequest {
            pcm: &[-0.0, 0.125],
            ..request()
        };
        assert!(!session.transcribe(distinct, control)?.cache_hit);
        drop(session);
        assert!(engine.pcm.is_empty());
        assert!(!engine.transcribe(distinct, control)?.cache_hit);
        assert!(engine.pcm.is_empty());
        Ok(())
    }

    #[test]
    fn a_forgotten_guard_cannot_seed_the_next_session() -> Result<(), EngineError> {
        let mut engine = MockAsr::new("x");
        let mut session = engine.session()?;
        session.transcribe(request(), Control::default())?;
        std::mem::forget(session);
        let mut fresh = engine.session()?;
        assert!(!fresh.transcribe(request(), Control::default())?.cache_hit);
        fresh.close()
    }

    #[test]
    fn cancellation_and_expiry_close_the_session_and_discard_drafts() -> Result<(), EngineError> {
        let calls = AtomicUsize::new(0);
        let stop = || calls.fetch_add(1, Ordering::Relaxed) == 2;
        let mut engine = MockAsr::new("xyz");
        for (control, expected) in [
            (
                Control {
                    cancelled: Some(&stop),
                    deadline: None,
                },
                EngineError::Cancelled,
            ),
            (
                Control {
                    deadline: Some(Instant::now()),
                    cancelled: None,
                },
                EngineError::DeadlineExceeded,
            ),
        ] {
            let mut session = engine.session()?;
            assert_eq!(session.transcribe(request(), control), Err(expected));
            assert_eq!(
                session.transcribe(request(), Control::default()),
                Err(EngineError::SessionClosed)
            );
            drop(session);
            assert!(engine.pcm.is_empty());
            assert!(!engine.transcribe(request(), Control::default())?.cache_hit);
        }
        Ok(())
    }

    #[test]
    fn a_panicking_cancellation_payload_still_closes_the_session() -> Result<(), EngineError> {
        struct PanickingPayload;
        impl Drop for PanickingPayload {
            fn drop(&mut self) {
                std::panic::resume_unwind(Box::new("payload destructor failed"));
            }
        }

        let calls = AtomicUsize::new(0);
        let probe = || {
            if calls.fetch_add(1, Ordering::Relaxed) == 1 {
                std::panic::resume_unwind(Box::new(PanickingPayload));
            }
            false
        };
        let mut engine = MockAsr::new("x");
        let mut session = engine.session()?;
        let control = Control {
            cancelled: Some(&probe),
            deadline: None,
        };
        assert_eq!(
            session.transcribe(request(), control),
            Err(EngineError::CallbackPanicked)
        );
        assert_eq!(
            session.transcribe(request(), Control::default()),
            Err(EngineError::SessionClosed)
        );
        drop(session);
        assert!(engine.pcm.is_empty());
        Ok(())
    }

    #[test]
    fn speculation_verifies_only_the_matching_prefix_and_obeys_the_budget()
    -> Result<(), EngineError> {
        let mut engine = MockAsr::new("xyz");
        let mut session = engine.session()?;
        let mut req = request();
        let first = session.transcribe(req, Control::default())?;
        assert!(first.eos);
        req.draft = &first.tokens;
        let same = session.transcribe(req, Control::default())?;
        assert_eq!((same.verified, same.cropped), (4, 0));
        let mut wrong = first.tokens.clone();
        wrong[1] = 0;
        req.draft = &wrong;
        let mismatch = session.transcribe(req, Control::default())?;
        assert_eq!((mismatch.verified, mismatch.cropped), (1, 2));
        assert_eq!(mismatch.tokens, first.tokens);
        req.max_tokens = 1;
        let limited = session.transcribe(req, Control::default())?;
        assert_eq!((limited.verified, limited.cropped), (1, 0));
        assert_eq!(limited.tokens.len(), 1);
        assert!(!limited.eos);
        Ok(())
    }

    #[test]
    fn invalid_inputs_are_rejected_before_decode() -> Result<(), EngineError> {
        let mut engine = MockAsr::new("");
        let oversized = vec![0.0; 560_001];
        for pcm in [
            &[][..],
            &[f32::NAN],
            &[f32::INFINITY],
            &[-1.001],
            &[1.1],
            &oversized,
        ] {
            let req = AsrRequest { pcm, ..request() };
            assert_eq!(
                engine.transcribe(req, Control::default()),
                Err(EngineError::InvalidInput("PCM"))
            );
        }
        for req in [
            AsrRequest {
                language: "pnc",
                ..request()
            },
            AsrRequest {
                language: "XX",
                ..request()
            },
            AsrRequest {
                context: "x\0y",
                ..request()
            },
            AsrRequest {
                draft: &[u32::MAX],
                ..request()
            },
            AsrRequest {
                max_tokens: 0,
                ..request()
            },
            AsrRequest {
                max_tokens: 97,
                ..request()
            },
        ] {
            assert!(matches!(
                engine.transcribe(req, Control::default()),
                Err(EngineError::InvalidInput(_))
            ));
        }
        for pcm in [&[-1.0][..], &[1.0], &oversized[..560_000]] {
            let req = AsrRequest {
                pcm,
                mode: Mode::Verbatim,
                ..request()
            };
            assert!(engine.transcribe(req, Control::default())?.eos);
        }
        Ok(())
    }

    #[test]
    fn rejects_context_exceeding_byte_limit() -> Result<(), EngineError> {
        let mut engine = MockAsr::new("x");
        let exact = "a".repeat(MAX_CONTEXT_BYTES);
        let over = "a".repeat(MAX_CONTEXT_BYTES + 1);

        assert_eq!(validate_prompt(&exact, "fr", 96), Ok(()));
        assert_eq!(
            validate_prompt(&over, "fr", 96),
            Err(EngineError::ContextTooLong)
        );
        assert!(
            engine
                .transcribe(
                    AsrRequest {
                        context: &exact,
                        ..request()
                    },
                    Control::default(),
                )?
                .eos
        );
        assert_eq!(
            engine.transcribe(
                AsrRequest {
                    context: &over,
                    ..request()
                },
                Control::default(),
            ),
            Err(EngineError::ContextTooLong)
        );
        Ok(())
    }

    #[test]
    fn transcribe_preserves_native_failures_over_late_stop_and_upgrades_panics()
    -> Result<(), EngineError> {
        // NativeFailure and InvalidOutput survive an elapsed deadline or late cancellation.
        for err in [EngineError::NativeFailure(5), EngineError::InvalidOutput] {
            let deadline = Instant::now() + Duration::from_millis(10);
            let mut backend = ScriptBackend::new(|_, _| {
                wait_past(deadline);
                Err(err)
            });
            let mut session = AsrSession::open(&mut backend)?;
            assert_eq!(
                session.transcribe(
                    request(),
                    Control {
                        deadline: Some(deadline),
                        cancelled: None,
                    },
                ),
                Err(err)
            );
            assert_eq!(
                session.transcribe(request(), Control::default()),
                Err(EngineError::SessionClosed)
            );
            drop(session);
            assert_eq!(backend.resets, 2);

            let cancelled = AtomicBool::new(false);
            let polls = AtomicUsize::new(0);
            let stop = || {
                polls.fetch_add(1, Ordering::Relaxed);
                cancelled.load(Ordering::Relaxed)
            };
            let mut backend = ScriptBackend::new(|_, _| {
                cancelled.store(true, Ordering::Relaxed);
                Err(err)
            });
            let mut session = AsrSession::open(&mut backend)?;
            assert_eq!(
                session.transcribe(
                    request(),
                    Control {
                        deadline: None,
                        cancelled: Some(&stop),
                    },
                ),
                Err(err)
            );
            assert_eq!(polls.load(Ordering::Relaxed), 1);
            drop(session);
            assert_eq!(backend.resets, 2);
        }

        // A callback panic latched during native decode upgrades Cancelled to CallbackPanicked.
        let armed = AtomicBool::new(false);
        let stop = || {
            assert!(!armed.load(Ordering::Relaxed), "predicate failed");
            false
        };
        let mut backend = ScriptBackend::new(|_, run| {
            armed.store(true, Ordering::Relaxed);
            // Mirrors ffi::poll catching the panic and returning LEXIS_CANCELLED.
            let _ = run.check();
            Err(EngineError::Cancelled)
        });
        let mut session = AsrSession::open(&mut backend)?;
        assert_eq!(
            session.transcribe(
                request(),
                Control {
                    deadline: None,
                    cancelled: Some(&stop),
                },
            ),
            Err(EngineError::CallbackPanicked)
        );
        assert_eq!(
            session.transcribe(request(), Control::default()),
            Err(EngineError::SessionClosed)
        );
        drop(session);
        assert_eq!(backend.resets, 2);

        // Late stop still prevents publishing Ok(output) and closes the session.
        let cancelled = AtomicBool::new(false);
        let stop = || cancelled.load(Ordering::Relaxed);
        let mut backend = ScriptBackend::new(|_, _| {
            cancelled.store(true, Ordering::Relaxed);
            Ok(sample_output())
        });
        let mut session = AsrSession::open(&mut backend)?;
        assert_eq!(
            session.transcribe(
                request(),
                Control {
                    deadline: None,
                    cancelled: Some(&stop),
                },
            ),
            Err(EngineError::Cancelled)
        );
        assert_eq!(
            session.transcribe(request(), Control::default()),
            Err(EngineError::SessionClosed)
        );
        drop(session);
        assert_eq!(backend.resets, 2);

        Ok(())
    }
}
