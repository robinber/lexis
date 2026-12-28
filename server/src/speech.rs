//! Speech recognition adapter between a resident model and the streaming state machine.

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use lexis_engine::{
    AsrEngine, AsrLimits, AsrModel, AsrOutput, AsrRequest, AsrSession, Cohere, Control,
    EngineError, Mode, TermBias,
};

use crate::{
    config::{Config, Speech},
    language::LanguagePack,
    progressive::SessionError,
    prompts::{ContextTooLong, PromptError, TranscriptionMode, WritingProfile, context_text},
    streaming::{RawBackend, RawDecode, RetryDecoder, StreamError},
};

/// Cooperative cancellation and deadline bounds for speech model startup.
#[derive(Clone, Copy, Default)]
pub struct LoadControl<'a> {
    /// Set to abandon startup.
    pub cancelled: Option<&'a AtomicBool>,
    /// Instant after which startup fails.
    pub deadline: Option<Instant>,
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
    speech: &Speech,
    samples: usize,
    control: LoadControl<'_>,
) -> Result<(), SessionError> {
    let pcm = vec![0.0; samples];
    let stopped = || {
        control
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    };
    for mode in [Mode::Clean, Mode::Verbatim] {
        check_load_control(control)?;
        let mode_limit = Instant::now() + speech.warmup_timeout();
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
                    max_tokens: speech.max_tokens,
                    bias: TermBias::default(),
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

const fn model_mode(mode: TranscriptionMode) -> Mode {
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
    Ok(context_text(pack, WritingProfile::default()))
}

fn validate_bias(
    terms: &[String],
    bias: crate::config::TermBias,
    limits: AsrLimits,
) -> Result<(), SessionError> {
    let bonus = |value: f32| value.is_finite() && value >= 0.0;
    let valid_term = |term: &String| {
        let trimmed = term.trim();
        !trimmed.is_empty() && trimmed.len() < limits.max_context_bytes && !trimmed.contains('\0')
    };
    if [bias.strength, bias.start_score, bias.depth_scaling]
        .into_iter()
        .all(bonus)
        && terms.iter().all(valid_term)
    {
        Ok(())
    } else {
        Err(decode_error(EngineError::InvalidInput("term bias")).into())
    }
}

/// One session borrows its model and cancellation flag from the owner thread.
pub struct SpeechBackend<'a> {
    session: AsrSession<'a>,
    cancelled: &'a AtomicBool,
    language: &'a str,
    context: String,
    mode: Mode,
    speech: Speech,
    pcm_bytes: Vec<u8>,
    pcm_f32: Vec<f32>,
}

impl RawBackend for SpeechBackend<'_> {
    type Features = usize;

    fn check_active(&mut self) -> Result<(), StreamError> {
        let stopped = || self.cancelled.load(Ordering::Acquire);
        self.session
            .check_active(Control {
                cancelled: Some(&stopped),
                deadline: None,
            })
            .map_err(decode_error)
    }

    fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
        let (samples, tail) = pcm.as_chunks::<2>();
        if !tail.is_empty() || samples.is_empty() {
            return Err(StreamError::InvalidFrame);
        }
        let start = if pcm.starts_with(&self.pcm_bytes) {
            self.pcm_bytes.len() / 2
        } else {
            self.pcm_bytes.clear();
            self.pcm_f32.clear();
            0
        };
        if start < samples.len() {
            let new_bytes = pcm.get(start * 2..).unwrap_or_default();
            self.pcm_bytes.extend_from_slice(new_bytes);
            let (new_samples, _) = new_bytes.as_chunks::<2>();
            self.pcm_f32.reserve(new_samples.len());
            self.pcm_f32.extend(
                new_samples
                    .iter()
                    .map(|sample| f32::from(i16::from_le_bytes(*sample)) / 32768.0),
            );
        }
        // The engine session owns the encoder features, keyed on these samples.
        Ok(samples.len())
    }

    fn decode(
        &mut self,
        len: &Self::Features,
        terms: &[String],
        draft: &[u32],
    ) -> Result<RawDecode, StreamError> {
        let Some(pcm) = self.pcm_f32.get(..*len) else {
            return Err(StreamError::InvalidFrame);
        };
        let output = transcribe_pcm(
            &mut self.session,
            self.cancelled,
            self.language,
            &self.context,
            self.mode,
            self.speech,
            pcm,
            terms,
            draft,
        )?;
        Ok(RawDecode {
            text: output.text,
            eos: output.eos,
            tokens: output.tokens,
            verified: output.verified,
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper borrowing SpeechBackend fields directly alongside pcm"
)]
fn transcribe_pcm(
    session: &mut AsrSession<'_>,
    cancelled: &AtomicBool,
    language: &str,
    context: &str,
    mode: Mode,
    speech: Speech,
    pcm: &[f32],
    terms: &[String],
    draft: &[u32],
) -> Result<AsrOutput, StreamError> {
    let favoured: Vec<&str> = terms.iter().map(|term| term.trim()).collect();
    let stopped = || cancelled.load(Ordering::Acquire);
    session
        .transcribe(
            AsrRequest {
                pcm,
                context,
                mode,
                language,
                draft,
                max_tokens: speech.max_tokens,
                bias: TermBias {
                    terms: &favoured,
                    strength: speech.bias.strength,
                    start_score: speech.bias.start_score,
                    depth_scaling: speech.bias.depth_scaling,
                },
            },
            Control {
                cancelled: Some(&stopped),
                deadline: None,
            },
        )
        .map_err(decode_error)
}

impl SpeechBackend<'_> {
    #[cfg(test)]
    fn transcribe(
        &mut self,
        pcm: &[f32],
        terms: &[String],
        draft: &[u32],
    ) -> Result<AsrOutput, StreamError> {
        transcribe_pcm(
            &mut self.session,
            self.cancelled,
            self.language,
            &self.context,
            self.mode,
            self.speech,
            pcm,
            terms,
            draft,
        )
    }
}

/// A resident speech model, created and used exclusively on its owner thread.
pub struct SpeechModel<M> {
    engine: M,
    language: String,
    pack: Option<Arc<LanguagePack>>,
    config: Config,
}

impl SpeechModel<Cohere> {
    /// Load both GGUF components and warm both modes.
    ///
    /// # Errors
    ///
    /// Propagates load, prompt preparation and warmup failures before readiness.
    pub fn load(
        model: &Path,
        mmproj: &Path,
        language: &str,
        pack: Option<Arc<LanguagePack>>,
        config: &Config,
        control: LoadControl<'_>,
    ) -> Result<Self, SessionError> {
        check_load_control(control)?;
        let engine = Cohere::load(model, mmproj).map_err(decode_error)?;
        Self::new(engine, language, pack, config, control)
    }
}

impl<M: AsrModel + AsrEngine> SpeechModel<M> {
    /// Check that `engine` accepts the language and the configured budget,
    /// then decode silence once in each mode.
    ///
    /// # Errors
    ///
    /// Returns an error for a pack of another language, a budget above the
    /// model's limit, an identifier the model rejects or a failed warmup.
    pub fn new(
        mut engine: M,
        language: &str,
        pack: Option<Arc<LanguagePack>>,
        config: &Config,
        control: LoadControl<'_>,
    ) -> Result<Self, SessionError> {
        check_load_control(control)?;
        let context = warmup_context(language, pack.as_deref())?;
        let speech = &config.speech;
        let limits = engine.limits();
        let invalid = |setting| Err(decode_error(EngineError::InvalidInput(setting)).into());
        if speech.max_tokens > limits.max_tokens {
            return invalid("token budget");
        }
        // A committed segment and the startup audio must both fit the model.
        if config.segmentation.max_segment_samples() > limits.max_samples {
            return invalid("segment length");
        }
        let Some(warmup) = speech
            .warmup_samples()
            .filter(|samples| (1..=limits.max_samples).contains(samples))
        else {
            return invalid("warmup length");
        };
        engine
            .validate_context(&context, Mode::Clean, language, speech.max_tokens)
            .map_err(decode_error)?;
        warmup_asr(&mut engine, &context, language, speech, warmup, control)?;
        Ok(Self {
            engine,
            language: language.to_owned(),
            pack,
            config: config.clone(),
        })
    }

    /// Build a decoder factory for a single call to `DictationSession::open`.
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
        let config = &self.config;
        move |mode, profile, terms| {
            let speech = config.speech;
            let context = context_text(pack, profile);
            let engine = available.as_deref_mut().ok_or(SessionError::Terminated)?;
            validate_bias(terms, speech.bias, engine.limits())?;
            match engine.validate_context(&context, model_mode(mode), language, speech.max_tokens) {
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
                    context,
                    mode: model_mode(mode),
                    speech,
                    pcm_bytes: Vec::new(),
                    pcm_f32: Vec::new(),
                },
                terms.to_vec(),
                config.mode(mode).reuse_drafts,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use lexis_engine::MockAsr;

    use super::*;
    use crate::streaming::{RATE, SegmentRecognizer};

    fn backend<'a>(
        engine: &'a mut MockAsr,
        cancelled: &'a AtomicBool,
        pack: Option<&'a LanguagePack>,
        language: &'a str,
    ) -> Result<SpeechBackend<'a>, EngineError> {
        Ok(SpeechBackend {
            session: engine.session()?,
            cancelled,
            language,
            context: context_text(pack, WritingProfile::Terminal),
            mode: Mode::Clean,
            speech: Speech::default(),
            pcm_bytes: Vec::new(),
            pcm_f32: Vec::new(),
        })
    }

    fn pack(code: &str) -> Result<Arc<LanguagePack>, Box<dyn std::error::Error>> {
        let mut data = crate::language::test_pack();
        data["code"] = code.into();
        data["profile_prefix"] = "x{profile}\n".into();
        Ok(Arc::new(LanguagePack::parse(data.to_string().as_bytes())?))
    }

    #[test]
    fn the_speech_context_is_the_selected_prefix_whatever_the_dictionary()
    -> Result<(), Box<dyn std::error::Error>> {
        let pack = pack("xx")?;
        assert!(warmup_context("yy", Some(&pack)).is_err());
        assert_eq!(
            warmup_context("xx", Some(&pack))?,
            format!("x{}\n", WritingProfile::default())
        );
        assert_eq!(warmup_context("yy", None)?, "");

        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        for (pack, language, prefix) in [(Some(&*pack), "xx", "xterminal\n"), (None, "yy", "")] {
            let mut backend = backend(&mut engine, &cancelled, pack, language)?;
            let first = backend.transcribe(&[0.5], &["y".into()], &[])?;
            let retry = backend.transcribe(&[0.5], &[], &[])?;
            // MockAsr exposes the exact context as one token per scalar.
            let tokens = |s: &str| s.chars().map(|ch| u32::from(ch) + 1).collect::<Vec<_>>();
            assert_eq!(first.prefix, tokens(prefix));
            assert_eq!(retry.prefix, tokens(prefix));
            assert!(retry.cache_hit);
        }
        Ok(())
    }

    #[test]
    fn new_terms_reuse_features_without_reusing_a_draft() -> Result<(), StreamError> {
        #[derive(Default)]
        struct Counter {
            encodes: usize,
            calls: Vec<(usize, usize)>,
        }
        impl RawBackend for Counter {
            type Features = ();

            fn encode(&mut self, _: &[u8]) -> Result<(), StreamError> {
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
        let mut decoder = RetryDecoder::new(Counter::default(), vec![], true);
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
        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        let pcm = [1, 0];
        for cancel in [true, false] {
            let backend = backend(&mut engine, &cancelled, None, "xx")?;
            let mut decoder = RetryDecoder::new(backend, vec![], true);
            assert_eq!(decoder.decode(&pcm, false)?.text, "x");
            if cancel {
                cancelled.store(true, Ordering::Release);
            } else {
                // Fail input validation after a successful preview.
                let invalid = vec![f32::NAN];
                assert!(
                    decoder
                        .backend_mut()
                        .transcribe(&invalid, &[], &[])
                        .is_err()
                );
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
        let mut backend = backend(&mut engine, &cancelled, None, "xx")?;
        assert_eq!(backend.encode(&[1]), Err(StreamError::InvalidFrame));
        let pcm = backend.encode(&[0, 128, 0, 0, 255, 127])?;
        assert_eq!(&backend.pcm_f32[..pcm], &[-1., 0., 32767. / 32768.]);
        let first = backend.decode(&pcm, &[], &[])?;
        assert!(first.eos);
        cancelled.store(true, Ordering::Release);
        assert!(backend.decode(&pcm, &[], &first.tokens).is_err());
        cancelled.store(false, Ordering::Release);
        assert!(backend.decode(&pcm, &[], &[]).is_err());
        Ok(())
    }

    #[test]
    fn incremental_encode_extends_prefix_and_factory_validates_bias()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut engine = MockAsr::new("x");
        let cancelled = AtomicBool::new(false);
        let mut backend = backend(&mut engine, &cancelled, None, "xx")?;
        let first_len = backend.encode(&[0, 128, 0, 0])?;
        let ptr_before = backend.pcm_f32.as_ptr();
        backend.pcm_f32.reserve(1);
        let extended_len = backend.encode(&[0, 128, 0, 0, 255, 127])?;
        assert_eq!(first_len, 2);
        assert_eq!(extended_len, 3);
        assert_eq!(backend.pcm_f32.as_ptr(), ptr_before);
        assert_eq!(
            &backend.pcm_f32[..extended_len],
            &[-1., 0., 32767. / 32768.]
        );
        // Non-prefix input replaces the cached buffer cleanly.
        let replaced_len = backend.encode(&[0, 64])?;
        assert_eq!(replaced_len, 1);
        assert_eq!(&backend.pcm_f32[..replaced_len], &[0.5]);

        let mut model = SpeechModel::new(
            MockAsr::new("x"),
            "xx",
            None,
            &Config::default(),
            LoadControl::default(),
        )?;
        let oversized = vec!["a".repeat(MockAsr::LIMITS.max_context_bytes)];
        let mut factory = model.decoder_factory(&cancelled);
        assert!(
            factory(
                TranscriptionMode::Clean,
                WritingProfile::default(),
                &oversized
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn a_model_is_checked_against_its_language_pack_and_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let config = Config::default();
        let load = |language: &str, pack, config: &Config| {
            SpeechModel::new(
                MockAsr::new("x"),
                language,
                pack,
                config,
                LoadControl::default(),
            )
        };
        assert!(load("xx", Some(pack("xx")?), &config).is_ok());
        assert!(load("xx", None, &config).is_ok());
        assert!(load("yy", Some(pack("xx")?), &config).is_err());
        assert!(load("XX", None, &config).is_err());
        let mut greedy = config.clone();
        greedy.speech.max_tokens = MockAsr::LIMITS.max_tokens + 1;
        assert!(load("xx", None, &greedy).is_err());
        Ok(())
    }

    #[test]
    fn segments_and_startup_audio_must_fit_the_model() -> Result<(), Box<dyn std::error::Error>> {
        use crate::streaming::{FRAME, FRAME_BYTES, Policy, StreamConfig, UpdateKind};

        let limit_ms = (MockAsr::LIMITS.max_samples / (RATE / 1000)) as u32;
        let load = |config: &Config| {
            SpeechModel::new(
                MockAsr::new("x"),
                "xx",
                None,
                config,
                LoadControl::default(),
            )
        };
        let fixed = |max_ms| {
            let mut config = Config::default();
            config.segmentation.policy = Policy::Fixed;
            config.segmentation.max_ms = max_ms;
            config
        };
        assert!(load(&fixed(limit_ms + 1)).is_err());
        for warmup_ms in [0, limit_ms + 1, u32::MAX] {
            let mut config = Config::default();
            config.speech.warmup_ms = warmup_ms;
            assert!(load(&config).is_err(), "{warmup_ms}");
        }
        let mut longest_warmup = Config::default();
        longest_warmup.speech.warmup_ms = limit_ms;
        assert!(load(&longest_warmup).is_ok());

        // The longest accepted segment commits through the real decoder.
        let config = fixed(limit_ms);
        let mut model = load(&config)?;
        let cancelled = AtomicBool::new(false);
        let mut factory = model.decoder_factory(&cancelled);
        let decoder = factory(TranscriptionMode::Clean, WritingProfile::default(), &[])?;
        let stream = StreamConfig {
            segmenter: config.segmenter(TranscriptionMode::Clean)?,
            preview_ms: u32::MAX,
            first_preview_ms: None,
            quiet_tail_ms: config.segmentation.quiet_tail_ms,
        };
        let mut processor = crate::streaming::StreamProcessor::new(stream, decoder)?;
        let frame = 1000_i16.to_le_bytes().repeat(FRAME);
        assert_eq!(frame.len(), FRAME_BYTES);
        let mut commits = Vec::new();
        while commits.is_empty() {
            processor.push_packet(&frame, false, None, |update| {
                if update.kind == UpdateKind::Commit {
                    commits.push(update);
                }
            })?;
        }
        assert_eq!(commits[0].end, MockAsr::LIMITS.max_samples);
        assert_eq!(commits[0].text, "x");
        Ok(())
    }

    #[test]
    fn each_mode_decides_whether_previews_seed_the_next_decode()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut config = Config::default();
        config.modes.clean.reuse_drafts = true;
        config.modes.verbatim.reuse_drafts = false;
        let mut model = SpeechModel::new(
            MockAsr::new("xy"),
            "xx",
            None,
            &config,
            LoadControl::default(),
        )?;
        for (mode, verified) in [
            (TranscriptionMode::Clean, 3),
            (TranscriptionMode::Verbatim, 0),
        ] {
            let cancelled = AtomicBool::new(false);
            let mut factory = model.decoder_factory(&cancelled);
            let mut decoder = factory(mode, WritingProfile::default(), &[])?;
            assert!(matches!(
                factory(mode, WritingProfile::default(), &[]),
                Err(SessionError::Terminated)
            ));
            decoder.decode(&[1, 0], false)?;
            decoder.decode(&[1, 0, 2, 0], false)?;
            assert_eq!(decoder.verified(), verified, "{mode}");
        }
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

        let speech = Speech::default();
        // Warmup always sets a bounded deadline and a cancellation predicate,
        // and clamps to an earlier caller deadline.
        let mut modes = Vec::new();
        let tight_deadline = Instant::now() + Duration::from_secs(2);
        let mut engine = ScriptAsr(|req: AsrRequest<'_>, ctl: Control<'_>| {
            modes.push(req.mode);
            assert_eq!(req.pcm.len(), RATE / 2);
            assert_eq!(req.max_tokens, speech.max_tokens);
            assert!(ctl.cancelled.is_some());
            assert!(ctl.deadline.is_some_and(|limit| limit <= tight_deadline));
            MockAsr::new("ok").transcribe(req, ctl)
        });
        warmup_asr(
            &mut engine,
            "",
            "xx",
            &speech,
            RATE / 2,
            LoadControl {
                cancelled: None,
                deadline: Some(tight_deadline),
            },
        )?;
        assert_eq!(modes, [Mode::Clean, Mode::Verbatim]);

        // Cancellation toggled during the first decode prevents the second
        // and propagates through Control.cancelled.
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
        let cancel = LoadControl {
            cancelled: Some(&cancelled),
            deadline: None,
        };
        assert!(warmup_asr(&mut cancelling, "", "xx", &speech, RATE / 2, cancel).is_err());
        assert_eq!(calls, 1);

        // A set flag or an expired deadline aborts before any decode.
        let mut untouched = 0;
        let mut probe = ScriptAsr(|req: AsrRequest<'_>, ctl: Control<'_>| {
            untouched += 1;
            MockAsr::new("ok").transcribe(req, ctl)
        });
        assert!(warmup_asr(&mut probe, "", "xx", &speech, RATE / 2, cancel).is_err());
        let expired = LoadControl {
            cancelled: None,
            deadline: Some(Instant::now()),
        };
        assert!(warmup_asr(&mut probe, "", "xx", &speech, RATE / 2, expired).is_err());
        assert_eq!(untouched, 0);
        Ok(())
    }
}
