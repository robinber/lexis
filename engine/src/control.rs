use std::{
    any::Any,
    cell::Cell,
    error::Error,
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    time::Instant,
};

/// Errors never include audio, model paths, prompt text or generated text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EngineError {
    /// Input did not satisfy the model or transport contract.
    InvalidInput(&'static str),
    /// The prompt and requested completion do not fit the context window.
    ContextTooLong,
    /// The client or the enclosing session cancelled this job.
    Cancelled,
    /// The monotonic deadline expired.
    DeadlineExceeded,
    /// The caller's cancellation predicate panicked.
    CallbackPanicked,
    /// The previous transcription failed and closed this session.
    SessionClosed,
    /// The native engine rejected the operation.
    NativeFailure(i32),
    /// The native engine reported an inconsistent result.
    InvalidOutput,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(field) => write!(f, "invalid engine input ({field})"),
            Self::ContextTooLong => f.write_str("model context window exceeded"),
            Self::Cancelled => f.write_str("generation cancelled"),
            Self::DeadlineExceeded => f.write_str("generation deadline exceeded"),
            Self::CallbackPanicked => f.write_str("cancellation predicate panicked"),
            Self::SessionClosed => f.write_str("transcription session closed"),
            Self::NativeFailure(status) => write!(f, "native engine failure (status {status})"),
            Self::InvalidOutput => f.write_str("invalid native engine output"),
        }
    }
}

impl Error for EngineError {}

/// Cooperative stop conditions borrowed only for one synchronous operation.
/// The predicate runs on the calling thread. It must return promptly and must
/// not re-enter the engine. A session can provide a dynamic deadline through
/// the predicate, e.g. for an early job started before microphone release.
#[derive(Clone, Copy, Default)]
pub struct Control<'a> {
    /// Abort when the monotonic clock reaches this instant.
    pub deadline: Option<Instant>,
    /// Return true to discard the entire result, including partial text.
    pub cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl fmt::Debug for Control<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Control")
            .field("deadline", &self.deadline)
            .field("has_predicate", &self.cancelled.is_some())
            .finish()
    }
}

// One call, one thread. Latch even a transient cancellation so an engine
// returning success after a stop request cannot publish a partial result.
pub(crate) struct Run<'a> {
    control: Control<'a>,
    stopped: Cell<Option<EngineError>>,
    // Even the panic payload may have a panicking destructor. Defer its drop
    // until the call has returned through the C ABI.
    panic: Cell<Option<Box<dyn Any + Send>>>,
}

impl<'a> Run<'a> {
    pub(crate) fn start(control: Control<'a>) -> Result<Self, EngineError> {
        let run = Self {
            control,
            stopped: Cell::new(None),
            panic: Cell::new(None),
        };
        run.check()?;
        Ok(run)
    }

    pub(crate) fn latched(&self) -> Option<EngineError> {
        self.stopped.get()
    }

    pub(crate) fn check(&self) -> Result<(), EngineError> {
        if let Some(reason) = self.stopped.get() {
            return Err(reason);
        }
        let cancelled = self.control.cancelled.is_some_and(|probe| {
            match catch_unwind(AssertUnwindSafe(probe)) {
                Ok(value) => value,
                Err(payload) => {
                    self.panic.set(Some(payload));
                    self.stopped.set(Some(EngineError::CallbackPanicked));
                    true
                }
            }
        });
        let reason = if cancelled {
            self.stopped.get().unwrap_or(EngineError::Cancelled)
        } else if self
            .control
            .deadline
            .is_some_and(|until| Instant::now() >= until)
        {
            EngineError::DeadlineExceeded
        } else {
            return Ok(());
        };
        self.stopped.set(Some(reason));
        Err(reason)
    }
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        if let Some(payload) = self.panic.take()
            && let Err(secondary) = catch_unwind(AssertUnwindSafe(|| drop(payload)))
        {
            // A hostile destructor can panic with another hostile payload.
            // Leak only that secondary payload to avoid recursive unwinding
            // and let the owner close the failed session normally.
            std::mem::forget(secondary);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::Duration,
    };

    fn wait_past(deadline: Instant) {
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(remaining.min(Duration::from_millis(2)));
        }
    }

    #[test]
    fn cancellation_and_callback_panics_are_latched() -> Result<(), EngineError> {
        for panic_on_poll in [false, true] {
            let count = AtomicUsize::new(0);
            let stop = || {
                let second = count.fetch_add(1, Ordering::Relaxed) == 1;
                assert!(!(panic_on_poll && second), "predicate failed");
                second
            };
            let run = Run::start(Control {
                cancelled: Some(&stop),
                deadline: None,
            })?;
            assert_eq!(run.latched(), None);
            let expected = if panic_on_poll {
                EngineError::CallbackPanicked
            } else {
                EngineError::Cancelled
            };
            assert_eq!(run.check(), Err(expected));
            assert_eq!(run.latched(), Some(expected));
            assert_eq!(run.check(), Err(expected));
            assert_eq!(count.load(Ordering::Relaxed), 2);
        }
        Ok(())
    }

    #[test]
    fn latched_does_not_repoll_callback_or_clock() -> Result<(), EngineError> {
        let flag = AtomicBool::new(false);
        let polls = AtomicUsize::new(0);
        let stop = || {
            polls.fetch_add(1, Ordering::Relaxed);
            flag.load(Ordering::Relaxed)
        };
        let run = Run::start(Control {
            cancelled: Some(&stop),
            deadline: None,
        })?;
        assert_eq!(polls.load(Ordering::Relaxed), 1);
        flag.store(true, Ordering::Relaxed);
        assert_eq!(run.latched(), None);
        assert_eq!(polls.load(Ordering::Relaxed), 1);
        assert_eq!(run.check(), Err(EngineError::Cancelled));
        assert_eq!(polls.load(Ordering::Relaxed), 2);
        assert_eq!(run.latched(), Some(EngineError::Cancelled));
        assert_eq!(polls.load(Ordering::Relaxed), 2);

        let deadline = Instant::now() + Duration::from_millis(10);
        let timed = Run::start(Control {
            cancelled: None,
            deadline: Some(deadline),
        })?;
        wait_past(deadline);
        assert_eq!(timed.latched(), None);
        assert_eq!(timed.check(), Err(EngineError::DeadlineExceeded));
        assert_eq!(timed.latched(), Some(EngineError::DeadlineExceeded));
        Ok(())
    }

    #[test]
    fn cancelled_takes_priority_over_deadline() {
        let expired = Control {
            deadline: Some(Instant::now()),
            cancelled: None,
        };
        assert_eq!(
            Run::start(expired).err(),
            Some(EngineError::DeadlineExceeded)
        );
        assert_eq!(
            Run::start(Control {
                cancelled: Some(&|| true),
                ..expired
            })
            .err(),
            Some(EngineError::Cancelled)
        );
    }
}
