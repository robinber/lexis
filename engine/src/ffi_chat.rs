use std::{
    ffi::{c_char, c_int, c_void},
    fmt,
    path::Path,
    ptr::{self, NonNull},
};

use super::{ErrorBuffer, NativeControl, c_string, copy_output, flag, model_path, status};
use crate::{
    ChatOptions, EngineError, ProofreadLimits, ProofreadOutput, ProofreadRequest, control::Run,
};

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Limits {
    min_context_tokens: usize,
    max_context_tokens: usize,
    max_tokens: usize,
    max_prompt_bytes: usize,
}

#[repr(C)]
struct Request {
    system: *const c_char,
    user: *const c_char,
    context_len: usize,
    draft: *const c_char,
    max_tokens: usize,
}

#[derive(Default)]
#[repr(C)]
struct Output {
    text: *const c_char,
    text_len: usize,
    prompt_tokens: usize,
    output_tokens: usize,
    drafted: usize,
    accepted: usize,
    rollbacks: usize,
    eos: c_int,
}

impl Output {
    fn valid_speculation(&self, speculative: bool) -> bool {
        if !speculative && self.drafted != 0 {
            return false;
        }
        self.accepted
            .checked_add(self.rollbacks)
            .is_some_and(|count| count <= self.drafted && count <= self.output_tokens)
    }
}

// SAFETY: Matches lexis_chat.h. The handle is opaque and every C entry
// point is noexcept. No C++ exception reaches Rust.
unsafe extern "C" {
    fn lexis_chat_get_limits(out: *mut Limits);
    fn lexis_chat_open(
        model: *const c_char,
        architecture: *const c_char,
        context_size: usize,
        speculative: c_int,
        out: *mut *mut c_void,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_chat_complete(
        engine: *mut c_void,
        request: *const Request,
        control: NativeControl,
        out: *mut Output,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_chat_reset(engine: *mut c_void, error: *mut ErrorBuffer) -> c_int;
    fn lexis_chat_forget(engine: *mut c_void, error: *mut ErrorBuffer) -> c_int;
    fn lexis_chat_free(engine: *mut c_void);
}

fn native_limits() -> Limits {
    let mut limits = Limits::default();
    // SAFETY: The pointer refers to writable, aligned storage that lives
    // through this call. The function writes four integers and retains
    // nothing.
    unsafe { lexis_chat_get_limits(&raw mut limits) };
    limits
}

// Exactly one owner. NonNull keeps both Send and Sync disabled.
pub(crate) struct ChatHandle {
    raw: NonNull<c_void>,
    context_size: usize,
    speculative: bool,
    limits: Limits,
}

impl fmt::Debug for ChatHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatHandle")
            .field("context_size", &self.context_size)
            .field("speculative", &self.speculative)
            .finish_non_exhaustive()
    }
}

impl ChatHandle {
    pub(crate) fn load(model: &Path, options: ChatOptions<'_>) -> Result<Self, EngineError> {
        let limits = native_limits();
        if !(limits.min_context_tokens..=limits.max_context_tokens)
            .contains(&options.context_tokens)
        {
            return Err(EngineError::InvalidInput("context size"));
        }
        let path = model_path(model)?;
        let architecture = c_string(options.architecture)?;
        let mut handle = ptr::null_mut();
        let mut error = ErrorBuffer::new();
        // SAFETY: The path and architecture are NUL-terminated and live for
        // this call. The output pointer and error storage are writable and
        // disjoint. Ownership transfers to the caller only on success.
        status(unsafe {
            lexis_chat_open(
                path.as_ptr(),
                architecture.as_ptr(),
                options.context_tokens,
                c_int::from(options.speculative),
                &raw mut handle,
                &raw mut error,
            )
        })?;
        let raw = NonNull::new(handle).ok_or(EngineError::InvalidOutput)?;
        Ok(Self {
            raw,
            context_size: options.context_tokens,
            speculative: options.speculative,
            limits,
        })
    }

    pub(crate) const fn limits(&self) -> ProofreadLimits {
        ProofreadLimits {
            max_tokens: self.limits.max_tokens,
            max_prompt_bytes: self.limits.max_prompt_bytes,
        }
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngineError> {
        let mut error = ErrorBuffer::new();
        // SAFETY: The live handle is exclusive and no reference to output
        // storage survives a call. Error storage is initialized and writable.
        status(unsafe { lexis_chat_reset(self.raw.as_ptr(), &raw mut error) })
    }

    pub(crate) fn forget(&mut self) -> Result<(), EngineError> {
        let mut error = ErrorBuffer::new();
        // SAFETY: The live handle is exclusive and no reference to output
        // storage survives a call. Error storage is initialized and writable.
        status(unsafe { lexis_chat_forget(self.raw.as_ptr(), &raw mut error) })
    }

    pub(crate) fn complete(
        &mut self,
        request: ProofreadRequest<'_>,
        run: &Run<'_>,
    ) -> Result<ProofreadOutput, EngineError> {
        let system = c_string(request.system)?;
        let user = c_string(request.user)?;
        let draft = c_string(request.draft)?;
        let native = Request {
            system: system.as_ptr(),
            user: user.as_ptr(),
            context_len: request.context_len,
            draft: draft.as_ptr(),
            max_tokens: request.max_tokens,
        };
        let mut output = Output::default();
        let mut error = ErrorBuffer::new();
        // SAFETY: The handle is exclusive. The request, its strings and the
        // callback state remain borrowed for the synchronous call only. Output and error
        // slots are initialized and disjoint. The callback runs on this thread.
        status(unsafe {
            lexis_chat_complete(
                self.raw.as_ptr(),
                &raw const native,
                NativeControl::new(run),
                &raw mut output,
                &raw mut error,
            )
        })?;
        let eos = flag(output.eos)?;
        if output.prompt_tokens == 0
            || output.output_tokens == 0
            || output.prompt_tokens.saturating_add(output.output_tokens) > self.context_size
            || output.output_tokens > request.max_tokens
            || !output.valid_speculation(self.speculative)
            || (!eos && output.text_len != 0)
        {
            return Err(EngineError::InvalidOutput);
        }
        // SAFETY: The successful result borrows text_len contiguous bytes
        // from the live handle. No reset or subsequent call can occur until
        // the copy completes under this exclusive borrow.
        let bytes =
            unsafe { copy_output(output.text.cast::<u8>(), output.text_len, i32::MAX as usize) }?;
        let text = String::from_utf8(bytes).map_err(|_| EngineError::InvalidOutput)?;
        Ok(ProofreadOutput {
            text,
            eos,
            output_tokens: output.output_tokens,
            prompt_tokens: output.prompt_tokens,
            drafted: output.drafted,
            accepted: output.accepted,
            rollbacks: output.rollbacks,
        })
    }
}

impl Drop for ChatHandle {
    fn drop(&mut self) {
        // SAFETY: Unique owner of the handle returned by lexis_chat_open.
        // All synchronous borrows ended before this final release.
        unsafe { lexis_chat_free(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::{Output, native_limits};

    #[test]
    fn the_native_build_reports_usable_limits() {
        let limits = native_limits();
        assert!(limits.min_context_tokens > 0);
        assert!(limits.max_context_tokens >= limits.min_context_tokens);
        assert!(limits.max_tokens > 0);
        assert!(limits.max_prompt_bytes > 0);
    }

    #[test]
    fn checks_rollback_counts_and_greedy_mode() {
        let mut output = Output {
            output_tokens: 4,
            ..Output::default()
        };
        assert!(output.valid_speculation(false));
        output.drafted = 5;
        output.accepted = 2;
        output.rollbacks = 1;
        assert!(output.valid_speculation(true));
        assert!(!output.valid_speculation(false));
        output.rollbacks = 3;
        assert!(!output.valid_speculation(true));
        output.rollbacks = usize::MAX;
        assert!(!output.valid_speculation(true));
        output.drafted = 2;
        output.rollbacks = 1;
        assert!(!output.valid_speculation(true));
    }
}
