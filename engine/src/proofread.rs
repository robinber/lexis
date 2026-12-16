use std::fmt;

#[cfg(any(test, feature = "test-support", feature = "native-gpu"))]
use crate::control::Run;
use crate::{Control, EngineError};

/// A single request for an already prepared pair of chat messages.
#[derive(Clone, Copy)]
pub struct ProofreadRequest<'a> {
    /// Instructions selected by the caller.
    pub system: &'a str,
    /// Input text and optional vocabulary selected by the caller.
    pub user: &'a str,
    /// Maximum sampled tokens including completion markers (1–1024).
    pub max_tokens: usize,
}

impl fmt::Debug for ProofreadRequest<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProofreadRequest")
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

#[cfg(any(test, feature = "test-support", feature = "native-gpu"))]
const MAX_PROMPT_BYTES: usize = 64 * 1024;

#[cfg(any(test, feature = "test-support", feature = "native-gpu"))]
impl ProofreadRequest<'_> {
    fn validate(&self) -> Result<(), EngineError> {
        if !(1..=1024).contains(&self.max_tokens) {
            return Err(EngineError::InvalidInput("token budget"));
        }
        if self.system.len().saturating_add(self.user.len()) > MAX_PROMPT_BYTES {
            return Err(EngineError::ContextTooLong);
        }
        if self.system.contains('\0') || self.user.contains('\0') {
            return Err(EngineError::InvalidInput("embedded NUL"));
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "native-gpu"))]
fn finish_proofread(
    result: Result<ProofreadOutput, EngineError>,
    reset: Result<(), EngineError>,
    run: &Run<'_>,
) -> Result<ProofreadOutput, EngineError> {
    let output = match result {
        Ok(output) => output,
        Err(err @ (EngineError::Cancelled | EngineError::DeadlineExceeded)) => {
            return Err(run.latched().unwrap_or(err));
        }
        Err(err) => return Err(err),
    };
    reset?;
    run.check()?;
    Ok(output)
}

/// A successful model call. An exhausted budget is reported without partial
/// text so the caller can retry or fall back to the original input.
#[derive(Clone, PartialEq, Eq)]
pub struct ProofreadOutput {
    /// Complete generated content, empty on truncation.
    pub text: String,
    /// Number of tokens after applying the embedded model template.
    pub prompt_tokens: usize,
    /// Number of sampled output tokens.
    pub output_tokens: usize,
    /// Number of tokens proposed by speculative decoding.
    pub drafted: usize,
    /// Number of proposals verified by the target model.
    pub accepted: usize,
    /// Number of speculative mismatches that required a cache rollback.
    pub rollbacks: usize,
    /// True if the model reached a terminal token or chat stop delimiter.
    pub eos: bool,
}

impl fmt::Debug for ProofreadOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProofreadOutput")
            .field("prompt_tokens", &self.prompt_tokens)
            .field("output_tokens", &self.output_tokens)
            .field("drafted", &self.drafted)
            .field("accepted", &self.accepted)
            .field("rollbacks", &self.rollbacks)
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

/// Stateless correction requests. Each completion has an independent history.
pub trait ProofreadEngine {
    /// Generate a correction. The caller still validates protected literals.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input, context overflow, interrupted
    /// generation, or backend failure. No partial correction is returned.
    fn proofread(
        &mut self,
        request: ProofreadRequest<'_>,
        control: Control<'_>,
    ) -> Result<ProofreadOutput, EngineError>;
}

/// CPU test double with one token per Unicode scalar, plus one end token.
/// It returns a configured fixture independently of any caller's prompts.
#[cfg(any(test, feature = "test-support"))]
pub struct MockProofreader {
    fixture: String,
}

#[cfg(any(test, feature = "test-support"))]
impl fmt::Debug for MockProofreader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockProofreader").finish_non_exhaustive()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl MockProofreader {
    /// Set the synthetic reply for each call.
    #[must_use]
    pub fn new(fixture: impl Into<String>) -> Self {
        Self {
            fixture: fixture.into(),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ProofreadEngine for MockProofreader {
    fn proofread(
        &mut self,
        request: ProofreadRequest<'_>,
        control: Control<'_>,
    ) -> Result<ProofreadOutput, EngineError> {
        let run = Run::start(control)?;
        request.validate()?;
        let mut chars = self.fixture.chars();
        let mut output_tokens = 0;
        let mut eos = false;
        while output_tokens < request.max_tokens {
            run.check()?;
            output_tokens += 1;
            if chars.next().is_none() {
                eos = true;
                break;
            }
        }
        let prompt_tokens = request.system.chars().count() + request.user.chars().count();
        run.check()?;
        Ok(ProofreadOutput {
            text: if eos {
                self.fixture.clone()
            } else {
                String::new()
            },
            prompt_tokens,
            output_tokens,
            drafted: 0,
            accepted: 0,
            rollbacks: 0,
            eos,
        })
    }
}

/// Thread-affine Qwen model. Each request gets fresh attention and recurrent
/// state and uses the model's embedded chat template.
#[cfg(feature = "native-gpu")]
#[derive(Debug)]
pub struct Qwen {
    handle: crate::ffi::QwenHandle,
}

#[cfg(feature = "native-gpu")]
impl Qwen {
    /// Load a Qwen GGUF model with speculative decoding enabled.
    ///
    /// # Errors
    ///
    /// Returns an error if the model path or context size is invalid, or the
    /// model cannot be loaded.
    pub fn load(model: &std::path::Path, context_size: usize) -> Result<Self, EngineError> {
        Self::load_with_speculation(model, context_size, true)
    }

    /// Load a Qwen GGUF model with 64 to 4096 context tokens. Disable
    /// speculation to use plain greedy decoding for comparison.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid path, invalid context size or model
    /// loading failure.
    pub fn load_with_speculation(
        model: &std::path::Path,
        context_size: usize,
        speculative: bool,
    ) -> Result<Self, EngineError> {
        if !(64..=4096).contains(&context_size) {
            return Err(EngineError::InvalidInput("context size"));
        }
        Ok(Self {
            handle: crate::ffi::QwenHandle::load(model, context_size, speculative)?,
        })
    }
}

#[cfg(feature = "native-gpu")]
impl ProofreadEngine for Qwen {
    fn proofread(
        &mut self,
        request: ProofreadRequest<'_>,
        control: Control<'_>,
    ) -> Result<ProofreadOutput, EngineError> {
        let run = Run::start(control)?;
        request.validate()?;
        let result = self.handle.complete(request, &run);
        // Release native output storage after copying. Preserve the request's
        // failure if cleanup also fails and never publish a late cancellation.
        let reset = self.handle.reset();
        finish_proofread(result, reset, &run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::{Duration, Instant},
    };

    fn request() -> ProofreadRequest<'static> {
        ProofreadRequest {
            system: "s",
            user: "u",
            max_tokens: 4,
        }
    }

    fn sample_output() -> ProofreadOutput {
        ProofreadOutput {
            text: "ok".to_owned(),
            prompt_tokens: 2,
            output_tokens: 3,
            drafted: 0,
            accepted: 0,
            rollbacks: 0,
            eos: true,
        }
    }

    fn wait_past(deadline: Instant) {
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(remaining.min(Duration::from_millis(2)));
        }
    }

    #[test]
    fn truncation_and_cancellation_never_publish_partial_text() -> Result<(), EngineError> {
        let mut engine = MockProofreader::new("xyz");
        let partial = engine.proofread(
            ProofreadRequest {
                max_tokens: 3,
                ..request()
            },
            Control::default(),
        )?;
        assert!(!partial.eos);
        assert!(partial.text.is_empty());
        assert_eq!(partial.output_tokens, 3);

        let calls = AtomicUsize::new(0);
        let stop = || calls.fetch_add(1, Ordering::Relaxed) == 2;
        let control = Control {
            cancelled: Some(&stop),
            deadline: None,
        };
        assert_eq!(
            engine.proofread(request(), control),
            Err(EngineError::Cancelled)
        );
        let expired = Control {
            cancelled: None,
            deadline: Some(Instant::now()),
        };
        assert_eq!(
            engine.proofread(request(), expired),
            Err(EngineError::DeadlineExceeded)
        );

        let complete = engine.proofread(request(), Control::default())?;
        assert!(complete.eos);
        assert_eq!(complete.text, "xyz");
        assert_eq!((complete.prompt_tokens, complete.output_tokens), (2, 4));
        assert_eq!(
            (complete.accepted, complete.drafted, complete.rollbacks),
            (0, 0, 0)
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_prompts_and_token_budgets() {
        let mut engine = MockProofreader::new("");
        for req in [
            ProofreadRequest {
                max_tokens: 0,
                ..request()
            },
            ProofreadRequest {
                max_tokens: 1025,
                ..request()
            },
            ProofreadRequest {
                system: "\0",
                ..request()
            },
            ProofreadRequest {
                user: "\0",
                ..request()
            },
        ] {
            assert!(matches!(
                engine.proofread(req, Control::default()),
                Err(EngineError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn rejects_prompts_exceeding_byte_limit() -> Result<(), EngineError> {
        let mut engine = MockProofreader::new("ok");
        let full = "a".repeat(MAX_PROMPT_BYTES);
        let over = "a".repeat(MAX_PROMPT_BYTES + 1);
        let half = "a".repeat(MAX_PROMPT_BYTES / 2);
        let half_plus_one = "a".repeat(MAX_PROMPT_BYTES - MAX_PROMPT_BYTES / 2 + 1);

        // Exact ceiling passes.
        assert!(
            engine
                .proofread(
                    ProofreadRequest {
                        system: "",
                        user: &full,
                        ..request()
                    },
                    Control::default(),
                )?
                .eos
        );
        assert!(
            engine
                .proofread(
                    ProofreadRequest {
                        system: &half,
                        user: &half,
                        ..request()
                    },
                    Control::default(),
                )?
                .eos
        );

        // One byte over the ceiling (single field or combined) fails with ContextTooLong.
        for (system, user) in [
            (over.as_str(), ""),
            ("", over.as_str()),
            ("s", full.as_str()),
            (half.as_str(), half_plus_one.as_str()),
        ] {
            assert_eq!(
                engine.proofread(
                    ProofreadRequest {
                        system,
                        user,
                        ..request()
                    },
                    Control::default(),
                ),
                Err(EngineError::ContextTooLong)
            );
        }
        Ok(())
    }

    #[test]
    fn finish_proofread_preserves_native_and_reset_failures_over_late_stop()
    -> Result<(), EngineError> {
        // NativeFailure and InvalidOutput are never masked by a late cancellation or deadline.
        for err in [EngineError::NativeFailure(5), EngineError::InvalidOutput] {
            let cancelled = AtomicBool::new(false);
            let polls = AtomicUsize::new(0);
            let stop = || {
                polls.fetch_add(1, Ordering::Relaxed);
                cancelled.load(Ordering::Relaxed)
            };
            let run = Run::start(Control {
                cancelled: Some(&stop),
                deadline: None,
            })?;
            cancelled.store(true, Ordering::Relaxed);
            assert_eq!(finish_proofread(Err(err), Ok(()), &run), Err(err));
            assert_eq!(polls.load(Ordering::Relaxed), 1);

            let deadline = Instant::now() + Duration::from_millis(10);
            let timed = Run::start(Control {
                cancelled: None,
                deadline: Some(deadline),
            })?;
            wait_past(deadline);
            assert_eq!(finish_proofread(Err(err), Ok(()), &timed), Err(err));
        }

        // Primary failure beats cleanup failure; cleanup failure beats late cancellation/deadline.
        let cancelled = AtomicBool::new(false);
        let stop = || cancelled.load(Ordering::Relaxed);
        let run = Run::start(Control {
            cancelled: Some(&stop),
            deadline: None,
        })?;
        cancelled.store(true, Ordering::Relaxed);
        assert_eq!(
            finish_proofread(
                Err(EngineError::NativeFailure(5)),
                Err(EngineError::NativeFailure(9)),
                &run,
            ),
            Err(EngineError::NativeFailure(5))
        );
        assert_eq!(
            finish_proofread(
                Ok(sample_output()),
                Err(EngineError::NativeFailure(9)),
                &run
            ),
            Err(EngineError::NativeFailure(9))
        );

        let deadline = Instant::now() + Duration::from_millis(10);
        let timed = Run::start(Control {
            cancelled: None,
            deadline: Some(deadline),
        })?;
        wait_past(deadline);
        assert_eq!(
            finish_proofread(
                Ok(sample_output()),
                Err(EngineError::NativeFailure(7)),
                &timed
            ),
            Err(EngineError::NativeFailure(7))
        );

        // Callback panic latched during native polling upgrades Cancelled/DeadlineExceeded.
        for native_stop in [EngineError::Cancelled, EngineError::DeadlineExceeded] {
            let armed = AtomicBool::new(false);
            let stop = || {
                assert!(!armed.load(Ordering::Relaxed), "predicate failed");
                false
            };
            let run = Run::start(Control {
                cancelled: Some(&stop),
                deadline: None,
            })?;
            armed.store(true, Ordering::Relaxed);
            assert_eq!(run.check(), Err(EngineError::CallbackPanicked));
            assert_eq!(
                finish_proofread(Err(native_stop), Ok(()), &run),
                Err(EngineError::CallbackPanicked)
            );
        }

        // Unlatched Cancelled stays Cancelled without repolling an expired deadline.
        let deadline = Instant::now() + Duration::from_millis(10);
        let timed = Run::start(Control {
            cancelled: None,
            deadline: Some(deadline),
        })?;
        wait_past(deadline);
        assert_eq!(
            finish_proofread(Err(EngineError::Cancelled), Ok(()), &timed),
            Err(EngineError::Cancelled)
        );

        // Successful completion + reset still never publishes after late cancellation or deadline.
        assert_eq!(
            finish_proofread(Ok(sample_output()), Ok(()), &run),
            Err(EngineError::Cancelled)
        );
        assert_eq!(
            finish_proofread(Ok(sample_output()), Ok(()), &timed),
            Err(EngineError::DeadlineExceeded)
        );

        // Active run returns Ok(output).
        let active = Run::start(Control::default())?;
        assert_eq!(
            finish_proofread(Ok(sample_output()), Ok(()), &active),
            Ok(sample_output())
        );
        Ok(())
    }
}
