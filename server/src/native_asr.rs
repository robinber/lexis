//! Native recognition adapter for the streaming state machine.

use crate::{
    language::LanguagePack,
    progressive::SessionError,
    prompts::{PromptError, TranscriptionMode, WritingProfile, context_for_pack},
    streaming::{RawBackend, RawDecode, StreamError},
};
use lexis_engine::{AsrEngine, AsrOutput, AsrRequest, AsrSession, Control, EngineError, Mode};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
#[cfg(feature = "native-gpu")]
use {
    crate::{prompts::ContextTooLong, streaming::RetryDecoder},
    lexis_engine::Cohere,
    std::{path::Path, sync::Arc},
};

const TOKEN_LIMIT: usize = 96;
const WARMUP_LIMIT: Duration = Duration::from_secs(30);

/// Cooperative cancellation and deadline bounds for speech model startup/warmup.
#[derive(Clone, Copy, Default)]
pub(crate) struct LoadControl<'a> {
    pub(crate) cancelled: Option<&'a AtomicBool>,
    pub(crate) deadline: Option<Instant>,
}

fn check_load_control(control: LoadControl<'_>) -> Result<(), SessionError> {
    if control
        .cancelled
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        return Err(decode_error(EngineError::Cancelled).into());
    }
    if control
        .deadline
        .is_some_and(|limit| Instant::now() >= limit)
    {
        return Err(decode_error(EngineError::DeadlineExceeded).into());
    }
    Ok(())
}

fn warmup_asr(
    engine: &mut impl AsrEngine,
    context: &str,
    language: &str,
    control: LoadControl<'_>,
) -> Result<(), SessionError> {
    let pcm = vec![0.0; 8_000];
    let stopped = || {
        control
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    };
    for mode in [Mode::Clean, Mode::Verbatim] {
        check_load_control(control)?;
        let mode_limit = Instant::now() + WARMUP_LIMIT;
        let deadline = control
            .deadline
            .map_or(mode_limit, |overall| overall.min(mode_limit));
        engine
            .transcribe(
                AsrRequest {
                    pcm: &pcm,
                    context,
                    mode,
                    language,
                    draft: &[],
                    max_tokens: TOKEN_LIMIT,
                },
                Control {
                    cancelled: Some(&stopped),
                    deadline: Some(deadline),
                },
            )
            .map_err(decode_error)?;
    }
    Ok(())
}

fn model_mode(mode: TranscriptionMode) -> Mode {
    match mode {
        TranscriptionMode::Clean => Mode::Clean,
        TranscriptionMode::Verbatim => Mode::Verbatim,
    }
}

fn decode_error(error: EngineError) -> StreamError {
    StreamError::Decode(error.to_string())
}

fn warmup_context(language: &str, pack: Option<&LanguagePack>) -> Result<String, PromptError> {
    if pack.is_some_and(|pack| pack.code() != language) {
        return Err(PromptError::InvalidResources(
            "speech language and pack code differ".into(),
        ));
    }
    context_for_pack(pack, WritingProfile::Codex, &[])
}

/// One session borrows its model and cancellation flag from the owner thread.
pub struct SpeechBackend<'a> {
    session: AsrSession<'a>,
    cancelled: &'a AtomicBool,
    language: &'a str,
    pack: Option<&'a LanguagePack>,
    profile: WritingProfile,
    mode: Mode,
}

impl RawBackend for SpeechBackend<'_> {
    type Features = Vec<f32>;

    fn check_active(&mut self) -> Result<(), StreamError> {
        let stopped = || self.cancelled.load(Ordering::Acquire);
        self.session
            .check_active(Control {
                cancelled: Some(&stopped),
                deadline: None,
            })
            .map_err(decode_error)
    }

    fn encode(&mut self, pcm: &[u8], _: TranscriptionMode) -> Result<Self::Features, StreamError> {
        let (samples, tail) = pcm.as_chunks::<2>();
        if !tail.is_empty() || samples.is_empty() {
            return Err(StreamError::InvalidFrame);
        }
        // The native session owns the GPU features, keyed on these samples.
        Ok(samples
            .iter()
            .map(|sample| f32::from(i16::from_le_bytes(*sample)) / 32768.0)
            .collect())
    }

    fn decode(
        &mut self,
        pcm: &Self::Features,
        terms: &[String],
        draft: &[u32],
    ) -> Result<RawDecode, StreamError> {
        let output = self.transcribe(pcm, terms, draft)?;
        Ok(RawDecode {
            text: output.text,
            eos: output.eos,
            tokens: output.tokens,
            verified: output.verified,
        })
    }
}

impl SpeechBackend<'_> {
    fn transcribe(
        &mut self,
        pcm: &[f32],
        terms: &[String],
        draft: &[u32],
    ) -> Result<AsrOutput, StreamError> {
        let context = context_for_pack(self.pack, self.profile, terms)
            .map_err(|error| StreamError::Decode(error.to_string()))?;
        let stopped = || self.cancelled.load(Ordering::Acquire);
        self.session
            .transcribe(
                AsrRequest {
                    pcm,
                    context: &context,
                    mode: self.mode,
                    language: self.language,
                    draft,
                    max_tokens: TOKEN_LIMIT,
                },
                Control {
                    cancelled: Some(&stopped),
                    deadline: None,
                },
            )
            .map_err(decode_error)
    }
}

/// A resident speech model, created and used exclusively on its owner thread.
#[cfg(feature = "native-gpu")]
pub struct SpeechModel {
    engine: Cohere,
    language: String,
    pack: Option<Arc<LanguagePack>>,
}

#[cfg(feature = "native-gpu")]
impl SpeechModel {
    /// Load both GGUF components, optionally apply the adapter and warm both modes.
    ///
    /// # Errors
    ///
    /// Propagates load, prompt preparation and warmup failures before readiness.
    pub fn load(
        model: &Path,
        mmproj: &Path,
        adapter: Option<&Path>,
        language: &str,
    ) -> Result<Self, SessionError> {
        let pack = crate::language::builtin(language).map_err(PromptError::from)?;
        Self::load_with_pack(
            model,
            mmproj,
            adapter,
            language,
            pack,
            LoadControl::default(),
        )
    }

    pub(crate) fn load_with_pack(
        model: &Path,
        mmproj: &Path,
        adapter: Option<&Path>,
        language: &str,
        pack: Option<Arc<LanguagePack>>,
        control: LoadControl<'_>,
    ) -> Result<Self, SessionError> {
        check_load_control(control)?;
        let context = warmup_context(language, pack.as_deref())?;
        check_load_control(control)?;
        let mut engine = Cohere::load(model, mmproj, adapter).map_err(decode_error)?;
        warmup_asr(&mut engine, &context, language, control)?;
        Ok(Self {
            engine,
            language: language.to_owned(),
            pack,
        })
    }

    /// Build a decoder factory for a single call to DictationSession::open.
    /// A rejected profile can be retried with only the caller's terms.
    /// A successful call consumes the one exclusive model borrow.
    pub fn decoder_factory<'a>(
        &'a mut self,
        cancelled: &'a AtomicBool,
    ) -> impl FnMut(
        TranscriptionMode,
        WritingProfile,
        &[String],
    ) -> Result<RetryDecoder<SpeechBackend<'a>>, SessionError>
    + 'a {
        let mut available = Some(&mut self.engine);
        let language = self.language.as_str();
        let pack = self.pack.as_deref();
        move |mode, profile, terms| {
            let context = context_for_pack(pack, profile, terms)?;
            let native_mode = model_mode(mode);
            let engine = available.as_deref_mut().ok_or(SessionError::Terminated)?;
            match engine.validate_context(&context, native_mode, language, TOKEN_LIMIT) {
                Ok(()) => {}
                Err(EngineError::ContextTooLong) => {
                    return Err(SessionError::ContextTooLong(ContextTooLong::new(
                        "Writing context exceeds available decoder positions",
                    )));
                }
                Err(err) => return Err(decode_error(err).into()),
            }
            let engine = available.take().ok_or(SessionError::Terminated)?;
            let session = engine.session().map_err(decode_error)?;
            Ok(RetryDecoder::new(
                SpeechBackend {
                    session,
                    cancelled,
                    language,
                    pack,
                    profile,
                    mode: native_mode,
                },
                mode,
                terms.to_vec(),
                true,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lexis_engine::MockAsr;

    #[test]
    fn speech_context_uses_the_selected_prefix_even_on_empty_dictionary_retry()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut data = crate::language::test_pack();
        data["code"] = "xx".into();
        data["profile_prefix"] = "x{profile}\n".into();
        let pack = LanguagePack::parse(data.to_string().as_bytes())?;
        assert!(warmup_context("fr", Some(&pack)).is_err());
        assert_eq!(warmup_context("xx", Some(&pack))?, "xcodex\n");
        assert_eq!(warmup_context("unklang", None)?, "");

        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        for (pack, language, prefix) in [(Some(&pack), "xx", "xterminal\n"), (None, "unklang", "")]
        {
            let mut backend = SpeechBackend {
                session: engine.session()?,
                cancelled: &cancelled,
                language,
                pack,
                profile: WritingProfile::Terminal,
                mode: Mode::Clean,
            };
            let first = backend.transcribe(&[0.5], &["y".into()], &[])?;
            let retry = backend.transcribe(&[0.5], &[], &[])?;
            // MockAsr exposes the exact context as one token per scalar.
            let tokens = |s: &str| s.chars().map(|ch| u32::from(ch) + 1).collect::<Vec<_>>();
            assert_eq!(first.prefix, tokens(&format!("{prefix}y.")));
            assert_eq!(retry.prefix, tokens(prefix));
            assert!(retry.cache_hit);
        }
        Ok(())
    }

    #[test]
    fn new_terms_reuse_features_without_reusing_a_draft() -> Result<(), StreamError> {
        use crate::streaming::{RetryDecoder, SegmentRecognizer};

        #[derive(Default)]
        struct Counter {
            encodes: usize,
            calls: Vec<(usize, usize)>,
        }
        impl RawBackend for Counter {
            type Features = ();

            fn encode(&mut self, _: &[u8], _: TranscriptionMode) -> Result<(), StreamError> {
                self.encodes += 1;
                Ok(())
            }

            fn decode(
                &mut self,
                _: &(),
                terms: &[String],
                draft: &[u32],
            ) -> Result<RawDecode, StreamError> {
                self.calls.push((terms.len(), draft.len()));
                Ok(RawDecode {
                    text: terms.join(" "),
                    eos: true,
                    tokens: vec![12, 3],
                    verified: draft.len(),
                })
            }
        }
        let mut decoder =
            RetryDecoder::new(Counter::default(), TranscriptionMode::Clean, vec![], true);
        let pcm = [1, 0];
        decoder.decode(&pcm, false)?;
        decoder.replace_terms(vec!["x".into()]);
        assert_eq!(decoder.decode(&pcm, false)?.text, "x");
        assert_eq!(decoder.backend().encodes, 1);
        decoder.decode(&[1, 0, 2, 0], true)?;
        assert_eq!(decoder.backend().calls, [(0, 0), (1, 0), (1, 2)]);
        Ok(())
    }

    #[test]
    fn cached_preview_cannot_outlive_a_cancelled_or_failed_session()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::streaming::{RetryDecoder, SegmentRecognizer};

        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        let mode = TranscriptionMode::Clean;
        let pcm = [1, 0];
        for cancel in [true, false] {
            let backend = SpeechBackend {
                session: engine.session()?,
                cancelled: &cancelled,
                language: "fr",
                pack: Some(crate::language::french()?),
                profile: WritingProfile::Codex,
                mode: model_mode(mode),
            };
            let mut decoder = RetryDecoder::new(backend, mode, vec![], true);
            assert_eq!(decoder.decode(&pcm, false)?.text, "x");
            if cancel {
                cancelled.store(true, Ordering::Release);
            } else {
                // Fail ASR input validation after a successful preview.
                let invalid = vec![f32::NAN];
                assert!(decoder.backend_mut().decode(&invalid, &[], &[]).is_err());
            }
            assert!(decoder.decode(&pcm, true).is_err());
            cancelled.store(false, Ordering::Release);
            assert!(decoder.decode(&pcm, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn pcm_normalization_and_cancel_are_session_scoped() -> Result<(), Box<dyn std::error::Error>> {
        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        let mode = TranscriptionMode::Clean;
        let mut backend = SpeechBackend {
            session: engine.session()?,
            cancelled: &cancelled,
            language: "fr",
            pack: Some(crate::language::french()?),
            profile: WritingProfile::Codex,
            mode: model_mode(mode),
        };
        assert_eq!(backend.encode(&[1], mode), Err(StreamError::InvalidFrame));
        let pcm = backend.encode(&[0, 128, 0, 0, 255, 127], mode)?;
        assert_eq!(pcm, [-1., 0., 32767. / 32768.]);
        let first = backend.decode(&pcm, &[], &[])?;
        assert!(first.eos);
        cancelled.store(true, Ordering::Release);
        assert!(backend.decode(&pcm, &[], &first.tokens).is_err());
        cancelled.store(false, Ordering::Release);
        assert!(backend.decode(&pcm, &[], &[]).is_err());
        Ok(())
    }

    #[test]
    fn warmup_applies_bounded_deadline_and_obeys_cancellation()
    -> Result<(), Box<dyn std::error::Error>> {
        struct ScriptAsr<F>(F);
        impl<F> AsrEngine for ScriptAsr<F>
        where
            F: FnMut(AsrRequest<'_>, Control<'_>) -> Result<AsrOutput, EngineError>,
        {
            fn transcribe(
                &mut self,
                request: AsrRequest<'_>,
                control: Control<'_>,
            ) -> Result<AsrOutput, EngineError> {
                (self.0)(request, control)
            }
        }

        // Warmup always sets a bounded deadline and a cancellation predicate,
        // and clamps to an earlier caller deadline.
        let mut modes = Vec::new();
        let tight_deadline = Instant::now() + Duration::from_secs(2);
        let mut engine = ScriptAsr(|req: AsrRequest<'_>, ctl: Control<'_>| {
            modes.push(req.mode);
            assert!(ctl.cancelled.is_some());
            assert!(ctl.deadline.is_some_and(|limit| limit <= tight_deadline));
            MockAsr::new("ok").transcribe(req, ctl)
        });
        warmup_asr(
            &mut engine,
            "",
            "fr",
            LoadControl {
                cancelled: None,
                deadline: Some(tight_deadline),
            },
        )?;
        assert_eq!(modes, [Mode::Clean, Mode::Verbatim]);

        // Cancellation toggled during Clean warmup prevents Verbatim warmup
        // and propagates cancellation through Control.cancelled.
        let cancelled = AtomicBool::new(false);
        let mut calls = 0;
        let mut cancelling = ScriptAsr(|req: AsrRequest<'_>, ctl: Control<'_>| {
            calls += 1;
            let stop = ctl.cancelled.ok_or(EngineError::InvalidOutput)?;
            assert!(!stop());
            cancelled.store(true, Ordering::Release);
            assert!(stop());
            MockAsr::new("ok").transcribe(req, ctl)
        });
        assert!(
            warmup_asr(
                &mut cancelling,
                "",
                "fr",
                LoadControl {
                    cancelled: Some(&cancelled),
                    deadline: None,
                },
            )
            .is_err()
        );
        assert_eq!(calls, 1);

        // Pre-cancelled flag or already-expired deadline aborts before transcribe.
        let mut untouched = 0;
        let mut probe = ScriptAsr(|req: AsrRequest<'_>, ctl: Control<'_>| {
            untouched += 1;
            MockAsr::new("ok").transcribe(req, ctl)
        });
        assert!(
            warmup_asr(
                &mut probe,
                "",
                "fr",
                LoadControl {
                    cancelled: Some(&cancelled),
                    deadline: None,
                },
            )
            .is_err()
        );
        assert!(
            warmup_asr(
                &mut probe,
                "",
                "fr",
                LoadControl {
                    cancelled: None,
                    deadline: Some(Instant::now()),
                },
            )
            .is_err()
        );
        assert_eq!(untouched, 0);
        Ok(())
    }
}
