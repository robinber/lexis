// A chat model answering one system and user message pair with greedy decoding.
#include "lexis_chat.h"
#include "backend.hpp"

#include "chat.h"
#include "common.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// Tokens drafted for one evaluation. A mismatch can only roll back inside that
// evaluation, which therefore holds at most one more token than the draft.
constexpr size_t max_draft = 95;
// How many draft tokens the answer may skip before a match of one token is
// more likely a coincidence.
constexpr size_t max_skipped = 3;
constexpr size_t min_context = 64;
constexpr size_t max_context = 4096;
constexpr size_t max_budget = 1024;
constexpr size_t max_prompt_bytes = 64 * 1024;
constexpr llama_state_seq_flags state_flags =
    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;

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

// Index in the draft text of the token that should follow `token`, given that
// `expected` was the next one. Two tokens in a row place the answer reliably
// anywhere in the text. A single one only counts when it is close. Otherwise
// the answer added a token, and the expected one is still to come.
size_t follow(const llama_tokens & source, size_t expected, llama_token previous, llama_token token) {
    size_t best = source.size();
    size_t best_distance = source.size();
    for (size_t i = 1; i < source.size(); ++i) {
        const size_t distance = i > expected ? i - expected : expected - i;
        if (source[i] == token && source[i - 1] == previous && distance < best_distance) {
            best = i;
            best_distance = distance;
        }
    }
    if (best < source.size()) return best + 1;
    const size_t end = std::min(source.size(), expected + max_skipped + 1);
    for (size_t i = expected; i < end; ++i) {
        if (source[i] == token) return i + 1;
    }
    return expected;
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
    // Leave only the shared start of the prompt in the context when a request
    // ends, also on early exits.
    struct RequestMemory {
        lexis_chat & chat;

        ~RequestMemory() { chat.rewind(); }
    };

    llama_model_ptr model;
    common_chat_templates_ptr templates;
    llama_context_ptr context;
    const size_t capacity;
    const bool speculative;
    // The evaluated system message and user context, and the recurrent state
    // right after them. Their attention cells stay in the context.
    llama_tokens prefix;
    std::vector<uint8_t> prefix_state;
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
        cp.n_rs_seq = speculative ? max_draft : 0;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1 + cp.n_rs_seq;
        context.reset(llama_init_from_model(model.get(), cp));
        const bool needs_rs = llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get());
        if (!context || !llama_get_memory(context.get()) || llama_n_ctx(context.get()) < capacity ||
            (needs_rs && llama_n_rs_seq(context.get()) < cp.n_rs_seq) ||
            llama_n_ubatch(context.get()) < cp.n_outputs_max) {
            lexis::fail(LEXIS_ERROR, "Chat context cannot support the requested batch");
        }
    }

    void save_prefix(llama_tokens tokens) {
        auto * ctx = context.get();
        prefix_state.resize(llama_state_seq_get_size_ext(ctx, 0, state_flags));
        if (prefix_state.empty() ||
            llama_state_seq_get_data_ext(ctx, prefix_state.data(), prefix_state.size(), 0, state_flags) !=
                prefix_state.size()) {
            lexis::fail(LEXIS_ERROR, "Cannot save the chat prefix");
        }
        prefix = std::move(tokens);
    }

    void rewind() {
        auto * ctx = context.get();
        auto * memory = llama_get_memory(ctx);
        llama_synchronize(ctx);
        if (!prefix.empty() &&
            llama_state_seq_set_data_ext(ctx, prefix_state.data(), prefix_state.size(), 0, state_flags) ==
                prefix_state.size() &&
            llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(prefix.size()), -1)) {
            return;
        }
        forget();
    }

    void forget() {
        prefix.clear();
        llama_synchronize(context.get());
        llama_memory_clear(llama_get_memory(context.get()), true);
    }

    std::string complete(const lexis_chat_request & request, lexis_control control, lexis_chat_result & result) {
        const char * system = request.system;
        const char * user = request.user;
        const size_t budget = request.max_tokens;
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
        if (request.context_len > user_len) {
            lexis::fail(LEXIS_INVALID, "Chat context is longer than its message");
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
        llama_tokens history;
        size_t shared = 0;
        if (llama_vocab_get_add_bos(vocab)) {
            history.push_back(llama_vocab_bos(vocab));
        }
        for (const auto & part : prompt.parts) {
            if (part.text.empty()) {
                continue;
            }
            auto tmp = common_tokenize(vocab, part.text, /* add_special */ false,
                                       /* parse_special */ !part.is_input());
            if (part.is_input() && part.text == user) {
                // The last token of the context can merge with what follows.
                const auto alone = common_tokenize(vocab, part.text.substr(0, request.context_len), false, false);
                const auto end = std::mismatch(alone.begin(), alone.end(), tmp.begin(), tmp.end()).first;
                shared = history.size() + static_cast<size_t>(end - alone.begin());
            }
            history.insert(history.end(), tmp.begin(), tmp.end());
        }
        if (llama_vocab_get_add_eos(vocab)) {
            history.push_back(llama_vocab_eos(vocab));
        }
        if (history.empty() || history.size() >= capacity) {
            lexis::fail(LEXIS_CONTEXT, "Chat prompt leaves no generation space");
        }
        result.prompt_tokens = history.size();
        history.reserve(capacity);
        // Declare AbortGuard before RequestMemory so ~RequestMemory synchronizes
        // and rewinds memory while the abort callback is still installed.
        lexis::AbortGuard abort_guard(ctx, control);
        RequestMemory memory{*this};
        common_batch batch(ctx);
        if (!batch.batch) {
            lexis::fail(LEXIS_ERROR, "Cannot initialize chat generation");
        }

        auto evaluate = [&] {
            lexis::check(control);
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                // llama_process returns 2 when aborted via the abort callback.
                if (rc == 2) {
                    lexis::check(control);
                    lexis::fail(LEXIS_CANCELLED, "Request cancelled");
                }
                lexis::fail(LEXIS_ERROR, "Chat decode failed");
            }
            lexis::check(control);
        };
        const auto user_begin = history.begin() + static_cast<std::ptrdiff_t>(shared);
        if (prefix.empty() || !std::equal(prefix.begin(), prefix.end(), history.begin(), user_begin)) {
            forget();
        }

        // The answer mostly repeats the draft text, so its first tokens are
        // checked together with the end of the prompt.
        llama_tokens source;
        if (speculative) source = common_tokenize(vocab, request.draft, false, false);
        size_t next = 0; // the source token expected after the history
        llama_tokens draft;
        const auto propose = [&](size_t room) {
            const auto count = std::min({source.size() - next, max_draft, room});
            const auto begin = source.begin() + static_cast<std::ptrdiff_t>(next);
            draft.assign(begin, begin + static_cast<std::ptrdiff_t>(count));
            result.drafted += count;
        };
        const auto add_draft = [&] {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch.add(draft[i], static_cast<llama_pos>(history.size() + i), 0, true);
            }
        };
        propose(std::min(capacity - history.size(), budget) - 1);
        size_t last_batch = shared;
        if (!draft.empty()) {
            last_batch = std::max(shared, history.size() - std::min(history.size(), max_draft + 1 - draft.size()));
        }
        const size_t n_batch = llama_n_batch(ctx);
        for (size_t i = prefix.size(); i + 1 < history.size(); ++i) {
            batch.add(history[i], static_cast<llama_pos>(i), 0, false);
            const size_t done = i + 1;
            if (done == shared || done == last_batch || static_cast<size_t>(batch.size()) == n_batch) {
                evaluate();
                batch.clear();
            }
            if (done == shared) save_prefix({history.begin(), user_begin});
        }
        // Row of the logits that predict the next token.
        auto row = static_cast<int32_t>(batch.size());
        batch.add(history.back(), static_cast<llama_pos>(history.size() - 1), 0, true);
        add_draft();
        evaluate();

        common_chat_input answer;
        size_t checked = 0; // draft tokens the model has confirmed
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

            // Only tokens selected by the target sampler enter the history.
            // The row after the whole draft predicts a new token.
            if (checked < draft.size()) {
                if (token == draft[checked]) {
                    ++result.accepted;
                    history.push_back(token);
                    ++checked;
                    ++next;
                    ++row;
                    continue;
                }
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0,
                                         static_cast<llama_pos>(history.size()), -1)) {
                    lexis::fail(LEXIS_ERROR, "Cannot roll back chat draft");
                }
                ++result.rollbacks;
            }

            next = follow(source, next, history.back(), token);
            batch.clear();
            batch.add(token, static_cast<llama_pos>(history.size()), 0, true);
            history.push_back(token);
            propose(std::min(capacity - history.size(), budget - result.output_tokens) - 1);
            add_draft();
            evaluate();
            row = 0;
            checked = 0;
        }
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

extern "C" int lexis_chat_complete(lexis_chat * engine, const lexis_chat_request * request,
                                   lexis_control control, lexis_chat_result * out,
                                   lexis_error * error) noexcept {
    if (out) {
        *out = {};
    }
    return lexis::guard(error, [&] {
        if (!engine || !out || !request || !request->system || !request->user || !request->draft ||
            request->max_tokens == 0 || request->max_tokens > max_budget) {
            lexis::fail(LEXIS_INVALID, "Invalid chat request or token budget");
        }
        engine->output.clear();
        lexis_chat_result result{};
        auto text = engine->complete(*request, control, result);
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
        // RequestMemory has already rewound the context before returning.
        engine->output.clear();
    });
}

extern "C" int lexis_chat_forget(lexis_chat * engine, lexis_error * error) noexcept {
    return lexis::guard(error, [&] {
        if (!engine) {
            lexis::fail(LEXIS_INVALID, "Missing chat handle");
        }
        engine->forget();
    });
}

extern "C" void lexis_chat_free(lexis_chat * engine) noexcept {
    delete engine;
}
