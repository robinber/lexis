#ifndef LEXIS_QWEN_H
#define LEXIS_QWEN_H

#include "lexis_llama.h"
#ifdef __cplusplus
extern "C" {
#endif

// Same ownership and control contract as lexis_llama.h. Each completion is
// independent, including requests interrupted or truncated by the token limit.
typedef struct lexis_qwen lexis_qwen;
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
} lexis_qwen_result;

// speculative is 0 for greedy generation alone or 1 for ngram-simple (2, 32)
// with the same greedy target. The setting is immutable for this handle.
int lexis_qwen_open(const char * model, size_t context_size, int speculative,
                    lexis_qwen ** out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_qwen_complete(lexis_qwen * engine, const char * system_prompt, const char * user_prompt,
                        size_t max_tokens, lexis_control control,
                        lexis_qwen_result * out, lexis_error * error) LEXIS_NOEXCEPT;
int lexis_qwen_reset(lexis_qwen * engine, lexis_error * error) LEXIS_NOEXCEPT;
void lexis_qwen_free(lexis_qwen * engine) LEXIS_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#endif
