use std::{
    ffi::{c_char, c_int, c_void},
    fmt,
    path::Path,
    ptr::{self, NonNull},
};

use super::{ErrorBuffer, NativeControl, c_string, copy_output, flag, model_path, status};
use crate::{EngineError, ProofreadOutput, ProofreadRequest, control::Run};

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

// SAFETY: Matches lexis_qwen.h. The handle is opaque and every C entry
// point is noexcept. No C++ exception reaches Rust.
unsafe extern "C" {
    fn lexis_qwen_open(
        model: *const c_char,
        context_size: usize,
        speculative: c_int,
        out: *mut *mut c_void,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_qwen_complete(
        engine: *mut c_void,
        system: *const c_char,
        user: *const c_char,
        max_tokens: usize,
        control: NativeControl,
        out: *mut Output,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_qwen_reset(engine: *mut c_void, error: *mut ErrorBuffer) -> c_int;
    fn lexis_qwen_free(engine: *mut c_void);
}

// Exactly one owner. NonNull keeps both Send and Sync disabled.
pub(crate) struct QwenHandle {
    raw: NonNull<c_void>,
    context_size: usize,
    speculative: bool,
}

impl fmt::Debug for QwenHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QwenHandle")
            .field("context_size", &self.context_size)
            .field("speculative", &self.speculative)
            .finish_non_exhaustive()
    }
}

impl QwenHandle {
    pub(crate) fn load(
        model: &Path,
        context_size: usize,
        speculative: bool,
    ) -> Result<Self, EngineError> {
        let path = model_path(model)?;
        let mut handle = ptr::null_mut();
        let mut error = ErrorBuffer::new();
        // SAFETY: The UTF-8 path is NUL terminated and live for this call.
        // The output pointer and error storage are writable and disjoint.
        // Ownership transfers to the caller only on a successful return.
        status(unsafe {
            lexis_qwen_open(
                path.as_ptr(),
                context_size,
                c_int::from(speculative),
                &raw mut handle,
                &raw mut error,
            )
        })?;
        let raw = NonNull::new(handle).ok_or(EngineError::InvalidOutput)?;
        Ok(Self {
            raw,
            context_size,
            speculative,
        })
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngineError> {
        let mut error = ErrorBuffer::new();
        // SAFETY: The live handle is exclusive and no reference to output
        // storage survives a call. Error storage is initialized and writable.
        status(unsafe { lexis_qwen_reset(self.raw.as_ptr(), &raw mut error) })
    }

    pub(crate) fn complete(
        &mut self,
        request: ProofreadRequest<'_>,
        run: &Run<'_>,
    ) -> Result<ProofreadOutput, EngineError> {
        let system = c_string(request.system)?;
        let user = c_string(request.user)?;
        let mut output = Output::default();
        let mut error = ErrorBuffer::new();
        // SAFETY: The handle is exclusive. Both strings and callback state
        // remain borrowed for the synchronous call only. Output and error
        // slots are initialized and disjoint. The callback runs on this thread.
        status(unsafe {
            lexis_qwen_complete(
                self.raw.as_ptr(),
                system.as_ptr(),
                user.as_ptr(),
                request.max_tokens,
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

impl Drop for QwenHandle {
    fn drop(&mut self) {
        // SAFETY: Unique owner of the handle returned by lexis_qwen_open.
        // All synchronous borrows ended before this final release.
        unsafe { lexis_qwen_free(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::Output;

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
