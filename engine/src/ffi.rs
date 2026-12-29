//! The C++ ABI is private. Input storage lives through synchronous calls.
//! Each handle is a unique, thread-affine owner. Native results are copied
//! before calling another operation that could invalidate their storage.

use std::{
    ffi::{CString, c_char, c_int, c_void},
    path::Path,
    ptr, slice,
};

use crate::{EngineError, control::Run};

#[path = "ffi_chat.rs"]
mod chat;
pub(crate) use chat::ChatHandle;

#[path = "ffi_cohere.rs"]
mod cohere;
pub(crate) use cohere::CohereHandle;

#[repr(C)]
struct ErrorBuffer {
    message: [c_char; 512],
}

impl ErrorBuffer {
    fn new() -> Self {
        Self { message: [0; 512] }
    }
}

// Values of `enum lexis_status` in lexis_engine.h.
const OK: c_int = 0;
const INVALID: c_int = 1;
const CONTEXT: c_int = 2;
const CANCELLED: c_int = 3;
const TIMEOUT: c_int = 4;

// Native exception messages can include model paths or prompt fragments.
// Propagate stable status categories without logging those diagnostics.
fn status(code: c_int) -> Result<(), EngineError> {
    match code {
        OK => Ok(()),
        INVALID => Err(EngineError::InvalidInput("native request")),
        CONTEXT => Err(EngineError::ContextTooLong),
        CANCELLED => Err(EngineError::Cancelled),
        TIMEOUT => Err(EngineError::DeadlineExceeded),
        other => Err(EngineError::NativeFailure(other)),
    }
}

fn flag(value: c_int) -> Result<bool, EngineError> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(EngineError::InvalidOutput),
    }
}

fn c_string(value: &str) -> Result<CString, EngineError> {
    CString::new(value).map_err(|_| EngineError::InvalidInput("embedded NUL"))
}

fn model_path(path: &Path) -> Result<CString, EngineError> {
    let utf8 = path
        .to_str()
        .filter(|value| !value.is_empty())
        .ok_or(EngineError::InvalidInput("model path"))?;
    c_string(utf8)
}

#[repr(C)]
struct NativeControl {
    check: unsafe extern "C" fn(*mut c_void) -> c_int,
    data: *mut c_void,
}

impl NativeControl {
    fn new(run: &Run<'_>) -> Self {
        Self {
            check: poll,
            data: ptr::from_ref(run).cast_mut().cast(),
        }
    }
}

// SAFETY: In both headers, check(data) receives exactly the data supplied
// with that function, synchronously on the calling thread, without reentry.
unsafe extern "C" fn poll(data: *mut c_void) -> c_int {
    if data.is_null() {
        return CANCELLED;
    }
    // SAFETY: NativeControl::new supplies the aligned, initialized Run for
    // this call. It remains borrowed through the last callback. Run uses
    // single-threaded Cell interior mutability (no &mut aliasing, no pointer
    // retention, and no parallel calls are allowed).
    let run = unsafe { &*data.cast::<Run<'_>>() };
    // Run::check catches panics and defers dropping the payload until Rust
    // regains control. A callback panic requests immediate cancellation.
    match run.check() {
        Ok(()) => OK,
        Err(EngineError::DeadlineExceeded) => TIMEOUT,
        Err(_) => CANCELLED,
    }
}

/// # Safety
///
/// If the size and pointer checks pass, the native result must contain
/// `len` initialized elements of `T` in one live, immutable allocation.
unsafe fn copy_output<T: Copy>(
    data: *const T,
    len: usize,
    limit: usize,
) -> Result<Vec<T>, EngineError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if data.is_null()
        || !data.is_aligned()
        || len > limit
        || len.saturating_mul(size_of::<T>()) > isize::MAX.cast_unsigned()
    {
        return Err(EngineError::InvalidOutput);
    }
    // SAFETY: The caller guarantees initialized, stable, contiguous elements.
    // The checks above establish non-null alignment and the slice size bound.
    Ok(unsafe { slice::from_raw_parts(data, len) }.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Control;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn panicking_predicate_returns_cancellation_through_the_c_abi() -> Result<(), EngineError> {
        let armed = AtomicBool::new(false);
        let probe = || {
            assert!(!armed.load(Ordering::Relaxed), "predicate failed");
            false
        };
        let run = Run::start(Control {
            deadline: None,
            cancelled: Some(&probe),
        })?;
        let control = NativeControl::new(&run);
        armed.store(true, Ordering::Relaxed);
        // SAFETY: The exact function and data pair from NativeControl::new
        // is called synchronously, with run live on this thread.
        let code = unsafe { (control.check)(control.data) };
        assert_eq!(status(code), Err(EngineError::Cancelled));
        assert_eq!(run.check(), Err(EngineError::CallbackPanicked));
        Ok(())
    }

    #[test]
    fn output_copy_owns_bytes_and_checks_native_lengths() -> Result<(), EngineError> {
        let mut source = [1u8, 2];
        // SAFETY: source holds two initialized, immutable bytes during the copy.
        let owned = unsafe { copy_output(source.as_ptr(), source.len(), 2) }?;
        source.fill(0);
        assert_eq!(owned, [1, 2]);
        // SAFETY: The null pointer is never dereferenced for empty results.
        let empty = unsafe { copy_output::<u8>(ptr::null(), 0, 2) }?;
        assert!(empty.is_empty());
        // SAFETY: Invalid pointers and counts are rejected before creating a slice.
        let null = unsafe { copy_output::<u8>(ptr::null(), 1, 2) };
        assert_eq!(null, Err(EngineError::InvalidOutput));
        // SAFETY: source is initialized. Counts above the limit are rejected.
        let too_long = unsafe { copy_output(source.as_ptr(), source.len(), 1) };
        assert_eq!(too_long, Err(EngineError::InvalidOutput));
        Ok(())
    }
}
