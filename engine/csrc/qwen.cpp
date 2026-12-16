#include "lexis_qwen.h"
#include "backend.hpp"

#include "chat.h"
#include "common.h"
#include "llama-cpp.h"
#include "ngram-map.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace {

// A batch contains the sampled token plus its draft.
constexpr common_ngram_simple_config ngram{2, 32};
constexpr size_t max_context = 4096;
constexpr size_t max_budget = 1024;
constexpr size_t max_prompt_bytes = 64 * 1024;

size_t bounded_len(const char * text, size_t limit) {
    size_t len = 0;
    while (len <= limit && text[len] != '\0') {
        ++len;
    }
    return len;
}

void check_logits(llama_context * ctx, const llama_vocab * vocab, int32_t row) {
    const auto * scores = llama_get_logits_ith(ctx, row);
    if (!scores || !vocab) {
        lexis::fail(LEXIS_ERROR, "Missing Qwen logits");
    }
    const auto count = llama_vocab_n_tokens(vocab);
    if (count <= 0) {
        lexis::fail(LEXIS_ERROR, "Missing Qwen logits");
    }
    for (int32_t i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i])) {
            lexis::fail(LEXIS_ERROR, "Non-finite Qwen logits");
        }
    }
}

common_chat_session render(const common_chat_templates * templates, const llama_vocab * vocab,
                           std::string_view system, std::string_view user) {
    common_chat_templates_inputs inputs;
    inputs.messages.resize(2);
    inputs.messages[0].role = "system";
    inputs.messages[0].content = system;
    inputs.messages[1].role = "user";
    inputs.messages[1].content = user;
    inputs.use_jinja = true;
    // Rendering and parsing are separate. Match llama-server --reasoning off:
    // the template disables thinking, while the parser still separates its
    // empty generation prefix from user-visible message content.
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.enable_thinking = false;
    inputs.chat_template_kwargs["enable_thinking"] = "false";
    return common_chat_session(templates, vocab, inputs);
}

// No prefix reuse between corrections. Synchronize before clearing both the
// attention KV cache and Qwen's recurrent state, including on early exits.
struct RequestMemory {
    llama_context * context;

    ~RequestMemory() {
        llama_synchronize(context);
        llama_memory_clear(llama_get_memory(context), true);
    }
};

bool stop_at_delimiter(common_chat_input & answer, const common_chat_session & session) {
    for (const auto & stop : session.additional_stops()) {
        if (stop.empty()) {
            continue;
        }
        const auto boundary = answer.text.find(stop);
        if (boundary != std::string::npos) {
            answer.truncate(boundary);
            return true;
        }
    }
    return false;
}

} // namespace

struct lexis_qwen {
    llama_model_ptr model;
    common_chat_templates_ptr templates;
    llama_context_ptr context;
    const size_t capacity;
    const bool speculative;
    std::string output;

    lexis_qwen(const char * path, size_t context_size, bool use_drafts)
        : capacity(context_size), speculative(use_drafts) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) {
            lexis::fail(LEXIS_ERROR, "Cannot load Qwen GGUF model");
        }
        char architecture[64]{};
        if (llama_model_meta_val_str(model.get(), "general.architecture", architecture,
                                     sizeof(architecture)) < 0 ||
            std::string_view(architecture) != "qwen35" ||
            !llama_model_chat_template(model.get(), nullptr)) {
            lexis::fail(LEXIS_INVALID, "Expected Qwen3.5 GGUF with an embedded chat template");
        }
        templates = common_chat_templates_init(model.get(), "");
        if (!templates || !common_chat_templates_was_explicit(templates.get())) {
            lexis::fail(LEXIS_INVALID, "Cannot use Qwen chat template");
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(capacity);
        cp.n_seq_max = 1;
        cp.n_batch = cp.n_ubatch = 512;
        // Hybrid Qwen3.5 must roll back recurrent state as well as attention
        // after a mismatch. The baseline uses no rollback or draft buffers.
        cp.n_rs_seq = speculative ? ngram.size_mgram : 0;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1 + cp.n_rs_seq;
        context.reset(llama_init_from_model(model.get(), cp));
        if (!context || !llama_get_memory(context.get()) || llama_n_ctx(context.get()) < capacity ||
            llama_n_rs_seq(context.get()) < cp.n_rs_seq || llama_n_ubatch(context.get()) < cp.n_outputs_max) {
            lexis::fail(LEXIS_ERROR, "Qwen context cannot support the requested batch");
        }
    }

    std::string complete(const char * system, const char * user, size_t budget,
                         lexis_control control, lexis_qwen_result & result) {
        auto * ctx = context.get();
        const auto * vocab = llama_model_get_vocab(model.get());
        lexis::check(control);
        const size_t system_len = bounded_len(system, max_prompt_bytes);
        if (system_len > max_prompt_bytes) {
            lexis::fail(LEXIS_CONTEXT, "Qwen prompt exceeds byte limit");
        }
        const size_t remaining_bytes = max_prompt_bytes - system_len;
        const size_t user_len = bounded_len(user, remaining_bytes);
        if (user_len > remaining_bytes) {
            lexis::fail(LEXIS_CONTEXT, "Qwen prompt exceeds byte limit");
        }
        auto session = render(templates.get(), vocab, std::string_view(system, system_len),
                              std::string_view(user, user_len));
        common_params_sampling sampling;
        session.apply_sampling(sampling);
        const auto prompt = session.prompt().str();
        if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 2)) {
            lexis::fail(LEXIS_CONTEXT, "Qwen prompt exceeds tokenizer limits");
        }
        lexis::check(control);
        // As in the pinned server's default chat_input_special mode, add
        // vocabulary BOS/EOS once and parse the template's control tokens.
        auto history = common_tokenize(vocab, prompt, true, true);
        if (history.empty() || history.size() >= capacity) {
            lexis::fail(LEXIS_CONTEXT, "Qwen prompt leaves no generation space");
        }
        result.prompt_tokens = history.size();
        history.reserve(capacity);
        RequestMemory memory{ctx};
        common_batch batch(ctx);
        llama_sampler_ptr greedy(llama_sampler_init_greedy());
        if (!batch.batch || !greedy) {
            lexis::fail(LEXIS_ERROR, "Cannot initialize Qwen generation");
        }

        auto evaluate = [&] {
            lexis::check(control);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                lexis::fail(LEXIS_ERROR, "Qwen decode failed");
            }
            lexis::check(control);
        };
        // Match the recurrent-model prefill boundaries in llama-server
        // (6790357d4, server-context.cpp, checkpoint_offsets). Changing the
        // batch shape can change greedy tokens. Keep no checkpoints or KV
        // between requests. The template supplies the user boundary.
        const auto user_start = session.message_delimiters().split(history).last_user_message_pos();
        constexpr size_t tail = 4;
        const size_t ubatch = llama_n_ubatch(ctx);
        for (size_t i = 0; i < history.size(); ++i) {
            const size_t remaining = history.size() - (i + 1);
            const bool last = remaining == 0;
            batch.add(history[i], static_cast<llama_pos>(i), 0, last);
            if (last || static_cast<llama_pos>(i + 1) == user_start ||
                remaining == tail || remaining == tail + ubatch ||
                static_cast<uint32_t>(batch.size()) == llama_n_batch(ctx)) {
                evaluate();
                batch.clear();
            }
        }

        common_chat_input answer;
        int32_t row = -1; // the last prefill output
        llama_tokens draft;
        for (;;) {
            lexis::check(control);
            check_logits(ctx, vocab, row);
            const auto token = llama_sampler_sample(greedy.get(), ctx, row);
            lexis::check(control);
            ++result.output_tokens;
            const bool eos = llama_vocab_is_eog(vocab, token);
            if (!eos) {
                const bool preserve = sampling.preserved_tokens.count(token) != 0;
                answer.append(common_token_to_piece(vocab, token, preserve), token);
            }
            if (eos || stop_at_delimiter(answer, session)) {
                result.eos = 1;
                return session.finish(answer).content;
            }
            if (result.output_tokens == budget || history.size() + 1 >= capacity) {
                return {}; // never publish partial corrections
            }

            // Row i predicts draft[i]. Only tokens selected by the target
            // sampler enter the history. The final row predicts a new token.
            if (row >= 0 && static_cast<size_t>(row) < draft.size()) {
                if (token == draft[row]) {
                    ++result.accepted;
                    history.push_back(token);
                    ++row;
                    continue;
                }
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0,
                                         static_cast<llama_pos>(history.size()), -1)) {
                    lexis::fail(LEXIS_ERROR, "Cannot roll back Qwen draft");
                }
                ++result.rollbacks;
            }

            if (speculative) {
                draft = common_ngram_simple_draft(ngram, history, token);
                const size_t remaining = std::min(capacity - history.size() - 1, budget - result.output_tokens);
                draft.resize(std::min(draft.size(), remaining - 1));
                result.drafted += draft.size();
            }
            batch.clear();
            batch.add(token, static_cast<llama_pos>(history.size()), 0, true);
            history.push_back(token);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch.add(draft[i], static_cast<llama_pos>(history.size() + i), 0, true);
            }
            evaluate();
            row = 0;
        }
    }
};

extern "C" int lexis_qwen_open(const char * model, size_t context_size, int speculative,
                               lexis_qwen ** out, lexis_error * error) noexcept {
    if (out) {
        *out = nullptr;
    }
    return lexis::guard(error, [&] {
        if (!out || !model || !*model || context_size < 64 || context_size > max_context) {
            lexis::fail(LEXIS_INVALID, "Expected a model path and 64 to 4096 context tokens");
        }
        if (speculative != 0 && speculative != 1) {
            lexis::fail(LEXIS_INVALID, "Expected 0 or 1 for Qwen speculation");
        }
        lexis::ensure_backend();
        *out = new lexis_qwen(model, context_size, speculative != 0);
    });
}

extern "C" int lexis_qwen_complete(lexis_qwen * engine, const char * system, const char * user,
                                   size_t max_tokens, lexis_control control, lexis_qwen_result * out,
                                   lexis_error * error) noexcept {
    if (out) {
        *out = {};
    }
    return lexis::guard(error, [&] {
        if (!engine || !out || !system || !user || max_tokens == 0 || max_tokens > max_budget) {
            lexis::fail(LEXIS_INVALID, "Invalid Qwen request or token budget");
        }
        engine->output.clear();
        lexis_qwen_result result{};
        auto text = engine->complete(system, user, max_tokens, control, result);
        lexis::check(control);
        engine->output = std::move(text);
        result.text = engine->output.data();
        result.text_len = engine->output.size();
        *out = result;
    });
}

extern "C" int lexis_qwen_reset(lexis_qwen * engine, lexis_error * error) noexcept {
    return lexis::guard(error, [&] {
        if (!engine) {
            lexis::fail(LEXIS_INVALID, "Missing Qwen handle");
        }
        // RequestMemory has already cleared the context before returning.
        engine->output.clear();
    });
}

extern "C" void lexis_qwen_free(lexis_qwen * engine) noexcept {
    delete engine;
}
