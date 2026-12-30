use std::{
    ffi::{CString, c_char, c_int, c_void},
    fmt,
    path::Path,
    ptr::{self, NonNull},
};

use super::{ErrorBuffer, NativeControl, c_string, copy_output, flag, model_path, status};
use crate::{AsrLimits, AsrOutput, AsrRequest, EngineError, Mode, control::Run};

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Limits {
    max_samples: usize,
    max_tokens: usize,
    context_tokens: usize,
    max_context_bytes: usize,
}

#[repr(C)]
struct Request {
    pcm: *const f32,
    samples: usize,
    context: *const c_char,
    mode: *const c_char,
    language: *const c_char,
    draft: *const i32,
    draft_len: usize,
    max_tokens: usize,
    terms: *const *const c_char,
    term_count: usize,
    strength: f32,
    start_score: f32,
    depth_scaling: f32,
}

#[derive(Default)]
#[repr(C)]
struct Output {
    text: *const c_char,
    text_len: usize,
    tokens: *const i32,
    token_count: usize,
    prefix: *const i32,
    prefix_len: usize,
    verified: usize,
    cropped: usize,
    eos: c_int,
    cache_hit: c_int,
}

// SAFETY: Matches lexis_cohere.h. Opaque engine pointers are never
// dereferenced by Rust. All entry points catch native exceptions.
unsafe extern "C" {
    fn lexis_cohere_get_limits(out: *mut Limits);
    fn lexis_cohere_open(
        model: *const c_char,
        mmproj: *const c_char,
        out: *mut *mut c_void,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_cohere_validate(
        engine: *mut c_void,
        context: *const c_char,
        mode: *const c_char,
        language: *const c_char,
        max_tokens: usize,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_cohere_decode(
        engine: *mut c_void,
        request: *const Request,
        control: NativeControl,
        out: *mut Output,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_cohere_reset(engine: *mut c_void, error: *mut ErrorBuffer) -> c_int;
    fn lexis_cohere_free(engine: *mut c_void);
}

fn mode_name(mode: Mode) -> &'static std::ffi::CStr {
    match mode {
        Mode::Clean => c"clean",
        Mode::Verbatim => c"verbatim",
    }
}

fn native_limits() -> Limits {
    let mut limits = Limits::default();
    // SAFETY: The pointer refers to writable, aligned storage that lives
    // through this call. The function writes four integers and retains
    // nothing.
    unsafe { lexis_cohere_get_limits(&raw mut limits) };
    limits
}

fn replacement_terms(
    current: &[CString],
    terms: &[&str],
) -> Result<Option<Vec<CString>>, EngineError> {
    if current.len() == terms.len()
        && current
            .iter()
            .zip(terms)
            .all(|(stored, term)| stored.as_bytes() == term.as_bytes())
    {
        return Ok(None);
    }
    terms
        .iter()
        .map(|term| c_string(term))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

// NonNull is neither Send nor Sync. Only this owner releases the allocation.
pub(crate) struct CohereHandle {
    raw: NonNull<c_void>,
    limits: Limits,
    terms: Vec<CString>,
}

impl fmt::Debug for CohereHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereHandle").finish_non_exhaustive()
    }
}

impl CohereHandle {
    pub(crate) fn load(model: &Path, mmproj: &Path) -> Result<Self, EngineError> {
        let model = model_path(model)?;
        let mmproj = model_path(mmproj)?;
        let mut handle = ptr::null_mut();
        let mut error = ErrorBuffer::new();
        // SAFETY: Both paths are stable C strings for this call. The distinct
        // out parameters are writable and the ABI transfers ownership only on
        // success.
        status(unsafe {
            lexis_cohere_open(
                model.as_ptr(),
                mmproj.as_ptr(),
                &raw mut handle,
                &raw mut error,
            )
        })?;
        let raw = NonNull::new(handle).ok_or(EngineError::InvalidOutput)?;
        Ok(Self {
            raw,
            limits: native_limits(),
            terms: Vec::new(),
        })
    }

    pub(crate) const fn limits(&self) -> AsrLimits {
        AsrLimits {
            max_samples: self.limits.max_samples,
            max_tokens: self.limits.max_tokens,
            max_context_bytes: self.limits.max_context_bytes,
        }
    }

    pub(crate) fn validate_context(
        &mut self,
        context: &str,
        mode: Mode,
        language: &str,
        max_tokens: usize,
    ) -> Result<(), EngineError> {
        let context = c_string(context)?;
        let language = c_string(language)?;
        let mut error = ErrorBuffer::new();
        // SAFETY: The live handle is exclusively borrowed. All three C strings
        // are NUL-terminated and valid for this synchronous call. The native
        // validator retains no input and receives distinct writable error storage.
        status(unsafe {
            lexis_cohere_validate(
                self.raw.as_ptr(),
                context.as_ptr(),
                mode_name(mode).as_ptr(),
                language.as_ptr(),
                max_tokens,
                &raw mut error,
            )
        })
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngineError> {
        // Session boundaries discard vocabulary even if the native reset fails.
        self.terms.clear();
        let mut error = ErrorBuffer::new();
        // SAFETY: Exclusive access to the live handle and distinct writable
        // error storage. No borrowed result from a previous call survives.
        status(unsafe { lexis_cohere_reset(self.raw.as_ptr(), &raw mut error) })
    }

    pub(crate) fn decode(
        &mut self,
        req: AsrRequest<'_>,
        run: &Run<'_>,
    ) -> Result<AsrOutput, EngineError> {
        let context = c_string(req.context)?;
        let language = c_string(req.language)?;
        let draft = req
            .draft
            .iter()
            .copied()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| EngineError::InvalidInput("draft"))?;
        if let Some(terms) = replacement_terms(&self.terms, req.bias.terms)? {
            self.terms = terms;
        }
        // Only the owning strings are cached. Pointers stay local to this call.
        let term_ptrs: Vec<_> = self.terms.iter().map(|term| term.as_ptr()).collect();
        let request = Request {
            pcm: req.pcm.as_ptr(),
            samples: req.pcm.len(),
            context: context.as_ptr(),
            mode: mode_name(req.mode).as_ptr(),
            language: language.as_ptr(),
            draft: if draft.is_empty() {
                ptr::null()
            } else {
                draft.as_ptr()
            },
            draft_len: draft.len(),
            max_tokens: req.max_tokens,
            terms: if term_ptrs.is_empty() {
                ptr::null()
            } else {
                term_ptrs.as_ptr()
            },
            term_count: term_ptrs.len(),
            strength: req.bias.strength,
            start_score: req.bias.start_score,
            depth_scaling: req.bias.depth_scaling,
        };
        let mut output = Output::default();
        let mut error = ErrorBuffer::new();
        // SAFETY: The handle is exclusive. PCM, draft, terms, UTF-8 C strings and
        // callback state live for the entire call. Array counts are element
        // lengths. The output and error slots are writable and disjoint. The
        // ABI never retains inputs or invokes the callback off-thread.
        status(unsafe {
            lexis_cohere_decode(
                self.raw.as_ptr(),
                &raw const request,
                NativeControl::new(run),
                &raw mut output,
                &raw mut error,
            )
        })?;
        if output.token_count == 0
            || output.token_count > req.max_tokens
            || output.prefix_len == 0
            || output.prefix_len.saturating_add(output.token_count) > self.limits.context_tokens
            || output.verified > draft.len().min(output.token_count)
            || output.cropped > draft.len()
        {
            return Err(EngineError::InvalidOutput);
        }
        // SAFETY: A successful decode exposes initialized contiguous token
        // arrays and text until the next handle call. Exclusive borrowing
        // holds them stable while the copies below are made.
        let tokens = unsafe { copy_output(output.tokens, output.token_count, req.max_tokens) }?;
        // SAFETY: The same native result guarantees prefix_len live i32 values.
        let prefix =
            unsafe { copy_output(output.prefix, output.prefix_len, self.limits.context_tokens) }?;
        // SAFETY: Native text comprises text_len bytes, immutable until reuse.
        let bytes =
            unsafe { copy_output(output.text.cast::<u8>(), output.text_len, i32::MAX as usize) }?;
        if tokens.get(..output.verified) != draft.get(..output.verified) {
            return Err(EngineError::InvalidOutput);
        }
        // Preserve the replacement marker for the caller's retry policy.
        let text = String::from_utf8(bytes)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned());
        Ok(AsrOutput {
            text,
            tokens: ids(tokens)?,
            prefix: ids(prefix)?,
            verified: output.verified,
            cropped: output.cropped,
            eos: flag(output.eos)?,
            cache_hit: flag(output.cache_hit)?,
        })
    }
}

fn ids(tokens: Vec<i32>) -> Result<Vec<u32>, EngineError> {
    tokens
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|_| EngineError::InvalidOutput)
}

impl Drop for CohereHandle {
    fn drop(&mut self) {
        // SAFETY: This non-cloneable owner uniquely holds the successful
        // open result. No calls or borrowed native results remain.
        unsafe { lexis_cohere_free(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::{EngineError, native_limits, replacement_terms};

    #[test]
    fn only_identical_ordered_terms_reuse_the_session_dictionary() -> Result<(), EngineError> {
        let terms = ["alpha", "bé"];
        let mut current = replacement_terms(&[], &terms)?.expect("first dictionary");
        let same = String::from("alpha");
        assert!(replacement_terms(&current, &[&same, "bé"])?.is_none());

        for changed in [&["Alpha", "bé"][..], &["bé", "alpha"], &["alpha"], &[]] {
            let next = replacement_terms(&current, changed)?.expect("different dictionary");
            assert!(
                next.iter()
                    .map(|s| s.as_bytes())
                    .eq(changed.iter().map(|s| s.as_bytes()))
            );
            assert_eq!(replacement_terms(&next, &terms)?, Some(current.clone()));
        }
        assert_eq!(
            replacement_terms(&current, &["alpha", "b\0é"]),
            Err(EngineError::InvalidInput("embedded NUL"))
        );
        current.clear();
        assert!(replacement_terms(&current, &terms)?.is_some());
        Ok(())
    }

    #[test]
    fn the_native_build_reports_usable_limits() {
        let limits = native_limits();
        assert!(limits.max_samples > 0);
        assert!(limits.max_tokens > 0);
        assert!(limits.context_tokens > limits.max_tokens);
        assert!(limits.max_context_bytes > 0);
    }
}
