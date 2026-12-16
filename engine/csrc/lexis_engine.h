#ifndef LEXIS_ENGINE_H
#define LEXIS_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define LEXIS_NOEXCEPT noexcept
#else
#define LEXIS_NOEXCEPT
#endif

// Contract shared by every model handle.
//
// One owner per handle. Calls on the same handle must be serialized, including
// reset and free. All input pointers and callback state are borrowed only for
// the call. Strings are NUL-terminated UTF-8. Array lengths count elements.
// Results are borrowed until the next call on that handle. Copy before reuse.
// A nonzero status invalidates all outputs except the caller-owned error.
enum lexis_status {
    LEXIS_OK = 0, LEXIS_INVALID = 1, LEXIS_CONTEXT = 2,
    LEXIS_CANCELLED = 3, LEXIS_TIMEOUT = 4, LEXIS_ERROR = 5
};
typedef struct { char message[512]; } lexis_error;
// A synchronous, non-reentrant callback returning OK, CANCELLED or TIMEOUT.
// The callback must never unwind. A null callback disables cancellation.
typedef struct { int (*check)(void *); void * data; } lexis_control;

#endif
