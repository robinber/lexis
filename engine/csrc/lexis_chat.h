#ifndef LEXIS_CHAT_H
#define LEXIS_CHAT_H

#include "lexis_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

// Chat model answering one system and user message pair per request. See
// lexis_engine.h for the handle contract. Each completion is independent,
// including requests interrupted or truncated by the token limit.
typedef struct lexis_chat lexis_chat;
typedef struct {
    const char * text;
    size_t text_len;
    size_t prompt_tokens;
    size_t output_tokens;
    size_t drafted;
    size_t accepted;
    // Number of nonterminal mismatches followed by a successful state rollback.
    size_t rollbacks;
    int eos;
} lexis_chat_result;

// Bounds on every handle and request. The values never change in a build.
typedef struct {
    size_t min_context_tokens;
    size_t max_context_tokens;
    size_t max_tokens;
    size_t max_prompt_bytes;
} lexis_chat_limits;

// out must point to writable storage. It receives the bounds above.
void lexis_chat_get_limits(lexis_chat_limits * out) LEXIS_NOEXCEPT;
// architecture is the required general.architecture of the model file, which
// must also embed a chat template. speculative is 0 for greedy generation
// alone or 1 to draft repeated n-grams for the same greedy target. Both
// settings are immutable for this handle.
int lexis_chat_open(const char * model, const char * architecture, size_t context_size,
                    int speculative, lexis_chat ** out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_chat_complete(lexis_chat * engine, const char * system_prompt, const char * user_prompt,
                        size_t max_tokens, lexis_control control,
                        lexis_chat_result * out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_chat_reset(lexis_chat * engine, lexis_error * error) LEXIS_NOEXCEPT;
void lexis_chat_free(lexis_chat * engine) LEXIS_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#endif
