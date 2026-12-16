use std::{
    ffi::{c_char, c_int, c_void},
    fmt,
    path::Path,
    ptr::{self, NonNull},
};

use super::{ErrorBuffer, NativeControl, c_string, copy_output, flag, model_path, status};
use crate::{AsrOutput, AsrRequest, EngineError, Mode, control::Run};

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

// SAFETY: Matches lexis_llama.h. Opaque engine pointers are never
// dereferenced by Rust. All entry points catch native exceptions.
unsafe extern "C" {
    fn lexis_cohere_open(
        model: *const c_char,
        mmproj: *const c_char,
        adapter: *const c_char,
        out: *mut *mut c_void,
        error: *mut ErrorBuffer,
    ) -> c_int;
    fn lexis_cohere_scale(engine: *mut c_void, scale: f32, error: *mut ErrorBuffer) -> c_int;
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

// NonNull is neither Send nor Sync. Only this owner releases the allocation.
pub(crate) struct CohereHandle(NonNull<c_void>);

impl fmt::Debug for CohereHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereHandle").finish_non_exhaustive()
    }
}

impl CohereHandle {
    pub(crate) fn load(
        model: &Path,
        mmproj: &Path,
        adapter: Option<&Path>,
    ) -> Result<Self, EngineError> {
        let model = model_path(model)?;
        let mmproj = model_path(mmproj)?;
        let adapter = adapter.map(model_path).transpose()?;
        let adapter_ptr = adapter.as_ref().map_or(ptr::null(), |path| path.as_ptr());
        let mut handle = ptr::null_mut();
        let mut error = ErrorBuffer::new();
        // SAFETY: All paths are stable C strings for this call. The optional
        // adapter may be null. The distinct out parameters are writable and
        // the ABI transfers ownership only on success.
        status(unsafe {
            lexis_cohere_open(
                model.as_ptr(),
                mmproj.as_ptr(),
                adapter_ptr,
                &raw mut handle,
                &raw mut error,
            )
        })?;
        NonNull::new(handle)
            .map(Self)
            .ok_or(EngineError::InvalidOutput)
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
                self.0.as_ptr(),
                context.as_ptr(),
                mode_name(mode).as_ptr(),
                language.as_ptr(),
                max_tokens,
                &raw mut error,
            )
        })
    }

    pub(crate) fn scale(&mut self, scale: f32) -> Result<(), EngineError> {
        let mut error = ErrorBuffer::new();
        // SAFETY: The live handle is exclusively borrowed. Error storage is
        // initialized and private to this synchronous call.
        status(unsafe { lexis_cohere_scale(self.0.as_ptr(), scale, &raw mut error) })
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngineError> {
        let mut error = ErrorBuffer::new();
        // SAFETY: Exclusive access to the live handle and distinct writable
        // error storage. No borrowed result from a previous call survives.
        status(unsafe { lexis_cohere_reset(self.0.as_ptr(), &raw mut error) })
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
        };
        let mut output = Output::default();
        let mut error = ErrorBuffer::new();
        // SAFETY: The handle is exclusive. PCM, draft, UTF-8 C strings and
        // callback state live for the entire call. Array counts are element
        // lengths. The output and error slots are writable and disjoint. The
        // ABI never retains inputs or invokes the callback off-thread.
        status(unsafe {
            lexis_cohere_decode(
                self.0.as_ptr(),
                &raw const request,
                NativeControl::new(run),
                &raw mut output,
                &raw mut error,
            )
        })?;
        if output.token_count == 0
            || output.token_count > req.max_tokens
            || output.prefix_len == 0
            || output.prefix_len.saturating_add(output.token_count) > 4096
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
        let prefix = unsafe { copy_output(output.prefix, output.prefix_len, 4096) }?;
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
        unsafe { lexis_cohere_free(self.0.as_ptr()) };
    }
}
