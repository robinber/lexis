// A chat model answering one system and user message pair with greedy decoding.
#include "lexis_chat.h"
#include "backend.hpp"

#include "chat.h"
#include "common.h"
#include "llama-cpp.h"
#include "ngram-map.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// A batch contains the sampled token plus its draft.
constexpr common_ngram_simple_config ngram{2, 32};
constexpr size_t min_context = 64;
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

bool no_progress(float, void *) {
    return true;
}

llama_token greedy(llama_context * ctx, const llama_vocab * vocab, int32_t row) {
    const auto * scores = llama_get_logits_ith(ctx, row);
    if (!scores || !vocab) {
        lexis::fail(LEXIS_ERROR, "Missing chat logits");
    }
    const auto count = llama_vocab_n_tokens(vocab);
    if (count <= 0) {
        lexis::fail(LEXIS_ERROR, "Missing chat logits");
    }
    if (!std::isfinite(scores[0])) {
        lexis::fail(LEXIS_ERROR, "Non-finite chat logits");
    }
    llama_token best = 0;
    float best_score = scores[0];
    for (int32_t i = 1; i < count; ++i) {
        const float score = scores[i];
        if (!std::isfinite(score)) {
            lexis::fail(LEXIS_ERROR, "Non-finite chat logits");
        }
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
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

// Only the static language-pack system prompt prefix (history[0..user_start])
// may be cached across requests. RequestMemory still synchronizes and clears
// both the attention KV cache and any recurrent state on every exit, including
// early exits, so zero user, dictionary, or transcript state ever persists.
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

struct lexis_chat {
    llama_model_ptr model;
    common_chat_templates_ptr templates;
    llama_context_ptr context;
    const size_t capacity;
    const bool speculative;
    std::string output;

    lexis_chat(const char * path, std::string_view expected, size_t context_size, bool use_drafts)
        : capacity(context_size), speculative(use_drafts) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.progress_callback = no_progress;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) {
            lexis::fail(LEXIS_ERROR, "Cannot load chat GGUF model");
        }
        char architecture[64]{};
        const auto arch_len = llama_model_meta_val_str(model.get(), "general.architecture",
                                                       architecture, sizeof(architecture));
        const auto ctx_train = llama_model_n_ctx_train(model.get());
        if (arch_len < 0 || static_cast<size_t>(arch_len) >= sizeof(architecture) ||
            std::string_view(architecture, static_cast<size_t>(arch_len)) != expected ||
            ctx_train < 0 || static_cast<size_t>(ctx_train) < capacity ||
            !llama_model_chat_template(model.get(), nullptr)) {
            lexis::fail(LEXIS_INVALID, "Unexpected architecture, context limit, or missing embedded chat template");
        }
        templates = common_chat_templates_init(model.get(), "");
        if (!templates || !common_chat_templates_was_explicit(templates.get())) {
            lexis::fail(LEXIS_INVALID, "Cannot use the embedded chat template");
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(capacity);
        cp.n_seq_max = 1;
        cp.n_batch = cp.n_ubatch = 512;
        // A hybrid model must roll back recurrent state as well as attention
        // after a mismatch. Greedy decoding alone needs neither buffer.
        cp.n_rs_seq = speculative ? ngram.size_mgram : 0;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1 + cp.n_rs_seq;
        context.reset(llama_init_from_model(model.get(), cp));
        const bool needs_rs = llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get());
        if (!context || !llama_get_memory(context.get()) || llama_n_ctx(context.get()) < capacity ||
            (needs_rs && llama_n_rs_seq(context.get()) < cp.n_rs_seq) ||
            llama_n_ubatch(context.get()) < cp.n_outputs_max) {
            lexis::fail(LEXIS_ERROR, "Chat context cannot support the requested batch");
        }
    }

    std::string complete(const char * system, const char * user, size_t budget,
                         lexis_control control, lexis_chat_result & result) {
        auto * ctx = context.get();
        const auto * vocab = llama_model_get_vocab(model.get());
        lexis::check(control);
        const size_t system_len = bounded_len(system, max_prompt_bytes);
        if (system_len > max_prompt_bytes) {
            lexis::fail(LEXIS_CONTEXT, "Chat prompt exceeds byte limit");
        }
        const size_t remaining_bytes = max_prompt_bytes - system_len;
        const size_t user_len = bounded_len(user, remaining_bytes);
        if (user_len > remaining_bytes) {
            lexis::fail(LEXIS_CONTEXT, "Chat prompt exceeds byte limit");
        }
        auto session = render(templates.get(), vocab, std::string_view(system, system_len),
                              std::string_view(user, user_len));
        common_params_sampling sampling;
        session.apply_sampling(sampling);
        const auto & prompt = session.prompt();
        size_t total_prompt_bytes = 0;
        for (const auto & part : prompt.parts) {
            if (part.text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 2) - total_prompt_bytes) {
                lexis::fail(LEXIS_CONTEXT, "Chat prompt exceeds tokenizer limits");
            }
            total_prompt_bytes += part.text.size();
        }
        lexis::check(control);
        // Match llama.cpp tools/server/server-common.cpp: BOS and EOS wrap the
        // whole sequence, and special tokens are parsed only in template parts.
        // Track input part token boundaries so we only ever cache a prefix
        // that ends after the system prompt and strictly before any user text.
        llama_tokens history;
        bool saw_first_input = false;
        size_t first_input_end = 0;
        size_t second_input_start = std::numeric_limits<size_t>::max();
        if (llama_vocab_get_add_bos(vocab)) {
            history.push_back(llama_vocab_bos(vocab));
        }
        for (const auto & part : prompt.parts) {
            if (part.text.empty()) {
                continue;
            }
            const bool is_input = part.is_input();
            const size_t part_start = history.size();
            auto tmp = common_tokenize(vocab, part.text, /* add_special */ false,
                                       /* parse_special */ !is_input);
            history.insert(history.end(), tmp.begin(), tmp.end());
            if (is_input && !tmp.empty()) {
                if (!saw_first_input) {
                    saw_first_input = true;
                    first_input_end = history.size();
                } else if (second_input_start == std::numeric_limits<size_t>::max()) {
                    second_input_start = part_start;
                }
            }
        }
        if (llama_vocab_get_add_eos(vocab)) {
            history.push_back(llama_vocab_eos(vocab));
        }
        if (history.empty() || history.size() >= capacity) {
            lexis::fail(LEXIS_CONTEXT, "Chat prompt leaves no generation space");
        }
        result.prompt_tokens = history.size();
        history.reserve(capacity);
        RequestMemory memory{ctx};
        lexis::AbortGuard abort_guard(ctx, control);
        common_batch batch(ctx);
        if (!batch.batch) {
            lexis::fail(LEXIS_ERROR, "Cannot initialize chat generation");
        }

        auto evaluate = [&] {
            lexis::check(control);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                lexis::fail(LEXIS_ERROR, "Chat decode failed");
            }
            lexis::check(control);
        };
        // Match the recurrent-model prefill boundaries in llama-server
        // (6790357d4, server-context.cpp, checkpoint_offsets). Changing the
        // batch shape can change greedy tokens. The template supplies the user
        // boundary; ONLY the static system prefix (history[0..user_start]) is
        // ever saved in cached_system_state, never any user, dictionary, or
        // transcript tokens.
        const std::string_view system_view(system, system_len);
        const auto user_start = session.message_delimiters().split(history).last_user_message_pos();
        const size_t system_prefix_len =
            (user_start > 0 && static_cast<size_t>(user_start) < history.size())
                ? static_cast<size_t>(user_start)
                : 0;
        const bool can_cache_system =
            !system_view.empty() && system_prefix_len > 0 && saw_first_input &&
            first_input_end <= system_prefix_len && system_prefix_len <= second_input_start;

        size_t prefill_start = 0;
        bool save_system_state = false;
        if (!can_cache_system) {
            clear_system_cache();
        } else {
            const bool tokens_match =
                cached_system_tokens.size() == system_prefix_len &&
                std::equal(cached_system_tokens.begin(), cached_system_tokens.end(),
                           history.begin());
            if (system_view == cached_system_text && tokens_match &&
                !cached_system_state.empty()) {
                // llama_state_seq_set_data synchronizes internally and restores
                // both attention KV and recurrent state for sequence 0.
                const size_t restored = llama_state_seq_set_data(
                    ctx, cached_system_state.data(), cached_system_state.size(), 0);
                if (restored == cached_system_state.size()) {
                    prefill_start = system_prefix_len;
                } else {
                    clear_system_cache();
                    llama_memory_clear(llama_get_memory(ctx), true);
                    save_system_state = true;
                }
            } else {
                save_system_state = true;
            }
        }

        constexpr size_t tail = 4;
        const size_t n_batch = llama_n_batch(ctx);
        const size_t ubatch = llama_n_ubatch(ctx);
        const size_t split_offset = tail + std::min<size_t>(n_batch, ubatch);
        for (size_t i = prefill_start; i < history.size(); ++i) {
            const size_t remaining = history.size() - (i + 1);
            const bool last = remaining == 0;
            const bool at_user_start = system_prefix_len > 0 && i + 1 == system_prefix_len;
            batch.add(history[i], static_cast<llama_pos>(i), 0, last);
            if (last || at_user_start ||
                remaining == tail || remaining == split_offset ||
                static_cast<uint32_t>(batch.size()) == n_batch) {
                evaluate();
                batch.clear();
                if (save_system_state && at_user_start) {
                    save_system_state = false;
                    // Caching is an optimization only; never fail a completion
                    // if snapshot allocation or capture does not succeed.
                    try {
                        const size_t sz = llama_state_seq_get_size(ctx, 0);
                        if (sz > 0 && sz <= max_system_state_bytes) {
                            std::vector<uint8_t> buf(sz);
                            // llama_state_seq_get_data synchronizes internally.
                            const size_t written = llama_state_seq_get_data(ctx, buf.data(), sz, 0);
                            if (written == sz) {
                                cached_system_text.assign(system_view);
                                cached_system_tokens.assign(
                                    history.begin(),
                                    history.begin() +
                                        static_cast<std::ptrdiff_t>(system_prefix_len));
                                cached_system_state = std::move(buf);
                            } else {
                                clear_system_cache();
                            }
                        } else {
                            clear_system_cache();
                        }
                    } catch (const std::bad_alloc &) {
                        clear_system_cache();
                    }
                }
            }
        }

        common_chat_input answer;
        int32_t row = -1; // the last prefill output
        llama_tokens draft;
        for (;;) {
            lexis::check(control);
            const auto token = greedy(ctx, vocab, row);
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
                    lexis::fail(LEXIS_ERROR, "Cannot roll back chat draft");
                }
                ++result.rollbacks;
            }

            if (speculative) {
                draft = common_ngram_simple_draft(ngram, history, token);
                const size_t remaining = std::min(capacity - history.size() - 1, budget - result.output_tokens);
                draft.resize(std::min(draft.size(), remaining - 1));
                const auto eog = std::find_if(draft.begin(), draft.end(), [vocab](llama_token tok) {
                    return llama_vocab_is_eog(vocab, tok);
                });
                if (eog != draft.end()) {
                    draft.erase(eog, draft.end());
                }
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

  private:
    // ONLY the static language-pack system prompt prefix (history[0..user_start])
    // is ever stored here. ZERO user, dictionary, or transcript bytes enter the
    // cache, and RequestMemory still clears the live context on every exit.
    static constexpr size_t max_system_state_bytes = 256 * 1024 * 1024;
    std::string cached_system_text;
    llama_tokens cached_system_tokens;
    std::vector<uint8_t> cached_system_state;

    void clear_system_cache() noexcept {
        cached_system_text.clear();
        cached_system_tokens.clear();
        cached_system_state.clear();
    }
};

extern "C" void lexis_chat_get_limits(lexis_chat_limits * out) noexcept {
    if (out) *out = {min_context, max_context, max_budget, max_prompt_bytes};
}

extern "C" int lexis_chat_open(const char * model, const char * architecture, size_t context_size,
                               int speculative, lexis_chat ** out, lexis_error * error) noexcept {
    if (out) {
        *out = nullptr;
    }
    return lexis::guard(error, [&] {
        if (!out || !model || !*model || !architecture || !*architecture ||
            context_size < min_context || context_size > max_context) {
            lexis::fail(LEXIS_INVALID, "Invalid chat model path, architecture or context size");
        }
        if (speculative != 0 && speculative != 1) {
            lexis::fail(LEXIS_INVALID, "Expected 0 or 1 for chat speculation");
        }
        lexis::ensure_backend();
        *out = new lexis_chat(model, architecture, context_size, speculative != 0);
    });
}

extern "C" int lexis_chat_complete(lexis_chat * engine, const char * system, const char * user,
                                   size_t max_tokens, lexis_control control, lexis_chat_result * out,
                                   lexis_error * error) noexcept {
    if (out) {
        *out = {};
    }
    return lexis::guard(error, [&] {
        if (!engine || !out || !system || !user || max_tokens == 0 || max_tokens > max_budget) {
            lexis::fail(LEXIS_INVALID, "Invalid chat request or token budget");
        }
        engine->output.clear();
        lexis_chat_result result{};
        auto text = engine->complete(system, user, max_tokens, control, result);
        lexis::check(control);
        engine->output = std::move(text);
        result.text = engine->output.data();
        result.text_len = engine->output.size();
        *out = result;
    });
}

extern "C" int lexis_chat_reset(lexis_chat * engine, lexis_error * error) noexcept {
    return lexis::guard(error, [&] {
        if (!engine) {
            lexis::fail(LEXIS_INVALID, "Missing chat handle");
        }
        // RequestMemory has already cleared the context before returning.
        engine->output.clear();
    });
}

extern "C" void lexis_chat_free(lexis_chat * engine) noexcept {
    delete engine;
}
