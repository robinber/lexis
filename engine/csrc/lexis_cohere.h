#ifndef LEXIS_COHERE_H
#define LEXIS_COHERE_H

#include "lexis_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

// Cohere Transcribe speech model. See lexis_engine.h for the handle contract.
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
    // Written forms favoured while decoding, independently of the context.
    const char * const * terms;
    size_t term_count;
    // Scale of every bonus, in logits. Zero disables biasing altogether.
    float strength;
    // Relative bonus of the first token of a term, then of each later one.
    // Later tokens also earn the logarithm of their depth.
    float start_score;
    float depth_scaling;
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

// Bounds on every request. The values never change in a build.
typedef struct {
    size_t max_samples;
    size_t max_tokens;
    size_t context_tokens;
    size_t max_context_bytes;
} lexis_cohere_limits;

// out must point to writable storage. It receives the bounds above.
void lexis_cohere_get_limits(lexis_cohere_limits * out) LEXIS_NOEXCEPT;
int lexis_cohere_open(const char * model, const char * mmproj, lexis_cohere ** out, lexis_error * error) LEXIS_NOEXCEPT;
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
