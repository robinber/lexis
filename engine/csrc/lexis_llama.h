#ifndef LEXIS_LLAMA_H
#define LEXIS_LLAMA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define LEXIS_NOEXCEPT noexcept
#else
#define LEXIS_NOEXCEPT
#endif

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
typedef struct lexis_cohere lexis_cohere;
typedef struct {
    const float * pcm;
    size_t samples;
    const char * context;
    const char * mode;
    const char * language;
    const int32_t * draft;
    size_t draft_len;
    size_t max_tokens;
} lexis_asr_request;

typedef struct {
    const char * text;
    size_t text_len;
    const int32_t * tokens;
    size_t token_count;
    const int32_t * prefix;
    size_t prefix_len;
    size_t verified;
    size_t cropped;
    int eos;
    int cache_hit;
} lexis_asr_result;

// adapter may be null. Loading an adapter enables it at scale 1.0.
int lexis_cohere_open(const char * model, const char * mmproj, const char * adapter,
                      lexis_cohere ** out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_cohere_scale(lexis_cohere * engine, float scale, lexis_error * error) LEXIS_NOEXCEPT;
// Validate the full decoder prefix and budget without changing either cache.
int lexis_cohere_validate(lexis_cohere * engine, const char * context, const char * mode,
                          const char * language, size_t max_tokens, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_cohere_decode(lexis_cohere * engine, const lexis_asr_request * request,
                        lexis_control control, lexis_asr_result * out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_cohere_reset(lexis_cohere * engine, lexis_error * error) LEXIS_NOEXCEPT;
void lexis_cohere_free(lexis_cohere * engine) LEXIS_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#endif
