// Cohere Transcribe 2.0 using the pinned llama.cpp encoder-decoder API.
// The prompt layout and draft verification follow the exported model.
#include "lexis_cohere.h"
#include "cohere_prefix.hpp"
#include "backend.hpp"
#include "context_biasing.h"

#include "llama-cpp.h"
#include "mtmd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<llama_token>;
constexpr size_t max_tokens = 96;
constexpr int sample_rate = 16000;
// The pinned mtmd frontend requires two 160-sample frames for normalization.
// Longer recordings must be segmented upstream before the 35 s chunk split.
constexpr size_t min_samples = 320;
constexpr size_t max_samples = 35 * sample_rate;
constexpr int threads = 4;
constexpr int32_t context_size = 4096;
constexpr size_t max_context_bytes = 64 * 1024;
constexpr size_t max_term_prefix_bytes = 8;
constexpr size_t max_term_bytes = max_context_bytes - max_term_prefix_bytes;
constexpr float max_bias_param = lexis::ContextBiasingTree::kMaxBiasParam;
static_assert(max_context_bytes <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
              "max_context_bytes must fit int32_t");

size_t bounded_len(const char * text, size_t limit) {
    size_t len = 0;
    while (len <= limit && text[len] != '\0') {
        ++len;
    }
    return len;
}

Tokens tokenize_with_status(const llama_vocab * vocab, const std::string & input, bool special,
                             int error_status, const char * error_msg) {
    if (input.empty()) return {};
    if (input.size() > max_context_bytes) {
        lexis::fail(error_status, error_msg);
    }
    Tokens result(context_size);
    const auto count = llama_tokenize(vocab, input.data(), static_cast<int32_t>(input.size()),
                                      result.data(), context_size, false, special);
    if (count < 0) lexis::fail(error_status, error_msg);
    result.resize(static_cast<size_t>(count));
    return result;
}

Tokens tokenize(const llama_vocab * vocab, const std::string & input, bool special) {
    return tokenize_with_status(vocab, input, special, LEXIS_CONTEXT, "Writing context is too long");
}

Tokens tokenize_term(const llama_vocab * vocab, const std::string & input) {
    return tokenize_with_status(vocab, input, false, LEXIS_INVALID, "Invalid Cohere bias term");
}

llama_token marker(const llama_vocab * vocab, const std::string & name) {
    const std::string tag = "<|" + name + "|>";
    llama_token token;
    if (llama_tokenize(vocab, tag.data(), static_cast<int32_t>(tag.size()), &token, 1, false, true) != 1 ||
        !llama_vocab_is_control(vocab, token)) {
        lexis::fail(LEXIS_INVALID, "Unsupported Cohere prompt marker");
    }
    return token;
}

Tokens make_prefix(const llama_model * model, const char * context_text, const char * mode_name,
                   const char * language_code, size_t budget) {
    if (!context_text || !mode_name || !language_code || !budget || budget > max_tokens) {
        lexis::fail(LEXIS_INVALID, "Invalid Cohere prefix or token budget");
    }
    const auto * vocab = llama_model_get_vocab(model);
    const std::string_view mode(mode_name);
    const std::string_view language(language_code);
    if (mode != "clean" && mode != "verbatim") {
        lexis::fail(LEXIS_INVALID, "Unknown transcription mode");
    }
    if (language != "unklang" &&
        ((language.size() != 2 && language.size() != 3) || language == "pnc" ||
         !std::all_of(language.begin(), language.end(), [](char c) { return c >= 'a' && c <= 'z'; }))) {
        lexis::fail(LEXIS_INVALID, "Invalid language code");
    }

    const size_t context_len = bounded_len(context_text, max_context_bytes);
    if (context_len > max_context_bytes) {
        lexis::fail(LEXIS_CONTEXT, "Writing context is too long");
    }

    // The exported BPE lacks the SentencePiece charsmap. Replace these
    // characters one for one, preserving consecutive spaces and their tokens.
    std::string context(context_text, context_len);
    for (char & ch : context) {
        if (ch == '\t' || ch == '\r' || ch == '\n') ch = ' ';
    }
    const auto plain = tokenize(vocab, context, false);
    if (plain != tokenize(vocab, context, true) ||
        std::any_of(plain.begin(), plain.end(), [vocab](llama_token token) {
            return llama_vocab_is_control(vocab, token) || llama_vocab_is_eog(vocab, token);
        })) {
        lexis::fail(LEXIS_INVALID, "Special token in writing context");
    }
    Tokens result{llama_model_decoder_start_token(model), marker(vocab, "startofcontext")};
    result.insert(result.end(), plain.begin(), plain.end());
    result.insert(result.end(), {marker(vocab, "startoftranscript"), marker(vocab, "pnc"),
                                 marker(vocab, mode_name), marker(vocab, language_code)});
    if (result.size() + budget > context_size) {
        lexis::fail(LEXIS_CONTEXT, "Writing context exceeds available decoder positions");
    }
    return result;
}

bool has_letter_or_digit(const llama_vocab * vocab, llama_token token) {
    if ((llama_vocab_get_attr(vocab, token) & LLAMA_TOKEN_ATTR_BYTE) != 0) {
        return false;
    }
    static constexpr std::array<std::string_view, 12> excluded{
        "\xE2\x96\x81",  // U+2581 SentencePiece word separator
        "\xC2\xA0",      // U+00A0 no-break space
        "\xC2\xAB",      // U+00AB left-pointing double angle quotation mark
        "\xC2\xBB",      // U+00BB right-pointing double angle quotation mark
        "\xE2\x80\x93",  // U+2013 en dash
        "\xE2\x80\x94",  // U+2014 em dash
        "\xE2\x80\x98",  // U+2018 left single quotation mark
        "\xE2\x80\x99",  // U+2019 right single quotation mark
        "\xE2\x80\x9C",  // U+201C left double quotation mark
        "\xE2\x80\x9D",  // U+201D right double quotation mark
        "\xE2\x80\xA6",  // U+2026 horizontal ellipsis
        "\xE2\x80\xAF",  // U+202F narrow no-break space
    };
    const std::string_view piece = llama_vocab_get_text(vocab, token);
    for (size_t i = 0; i < piece.size();) {
        const auto c = static_cast<unsigned char>(piece[i]);
        if (c < 0x80) {
            if (std::isalnum(c)) {
                return true;
            }
            ++i;
            continue;
        }
        const std::string_view rest = piece.substr(i);
        bool skip = false;
        for (const std::string_view seq : excluded) {
            if (rest.size() >= seq.size() && rest.substr(0, seq.size()) == seq) {
                i += seq.size();
                skip = true;
                break;
            }
        }
        if (!skip) {
            return true;
        }
    }
    return false;
}

struct ElisionPrefix {
    std::string text;
    Tokens tokens;
};

std::vector<ElisionPrefix> elision_prefixes(const llama_vocab * vocab) {
    static constexpr std::array<const char *, 2> raw_prefixes{
        "x'",
        "x\xE2\x80\x99",
    };
    std::vector<ElisionPrefix> result;
    result.reserve(raw_prefixes.size());
    for (const char * raw : raw_prefixes) {
        std::string text(raw);
        auto toks = tokenize_term(vocab, text);
        if (toks.empty()) continue;
        const bool dup = std::any_of(result.begin(), result.end(),
                                     [&](const ElisionPrefix & existing) {
                                         return existing.tokens == toks;
                                     });
        if (!dup) {
            result.push_back({std::move(text), std::move(toks)});
        }
    }
    return result;
}

// Token paths of one written form: as a separate word, and right after common
// apostrophe elisions, where it is split otherwise. Leading separators and
// punctuation stay unscored, so a list of commands does not favour every slash.
void add_term(const llama_vocab * vocab, const std::string & term,
              const std::vector<ElisionPrefix> & prefixes,
              std::vector<lexis::ContextBiasingTree::Phrase> & paths) {
    auto push_phrase = [&](lexis::ContextBiasingTree::Phrase phrase) {
        while (phrase.unscored < phrase.tokens.size() &&
               !has_letter_or_digit(vocab, phrase.tokens[phrase.unscored])) {
            ++phrase.unscored;
        }
        if (phrase.unscored < phrase.tokens.size()) {
            paths.push_back(std::move(phrase));
        }
    };
    push_phrase({tokenize_term(vocab, term), 0});
    for (const auto & prefix : prefixes) {
        auto elided = tokenize_term(vocab, prefix.text + term);
        const size_t n = prefix.tokens.size();
        if (elided.size() > n &&
            std::equal(prefix.tokens.begin(), prefix.tokens.end(), elided.begin())) {
            elided.erase(elided.begin(), elided.begin() + static_cast<std::ptrdiff_t>(n - 1));
            push_phrase({std::move(elided), 1});
        }
    }
}

std::string render(const llama_vocab * vocab, const Tokens & tokens) {
    std::string text(1024, '\0');
    auto write = [&] {
        return llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
                                text.data(), static_cast<int32_t>(text.size()), true, false);
    };
    auto count = write();
    if (count < 0 && count != std::numeric_limits<int32_t>::min()) {
        text.resize(static_cast<size_t>(-count));
        count = write();
    }
    if (count < 0) lexis::fail(LEXIS_ERROR, "Cohere detokenization failed");
    text.resize(static_cast<size_t>(count));
    const auto first = text.find_first_not_of(" \n\r\t");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \n\r\t") - first + 1);
}

} // namespace

struct lexis_cohere {
    // Reverse destruction releases batches and contexts before their model.
    llama_model_ptr model;
    llama_context_ptr ctx;
    mtmd::context_ptr audio;
    llama_batch_ext_ptr batch;
    lexis::TermBias bias;
    bool bias_active = false;
    std::vector<std::string> bias_terms;
    std::array<float, 3> bias_scores{};
    std::vector<float> cached_pcm;
    lexis::cohere::PrefixCache prefix_cache;
    Tokens tokens;
    std::string text;

    lexis_cohere(const char * decoder, const char * projector) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.progress_callback = [](float, void *) { return true; };
        model.reset(llama_model_load_from_file(decoder, mp));
        if (!model) lexis::fail(LEXIS_ERROR, "Cannot load Cohere decoder");

        char architecture[64]{};
        const auto arch_len = llama_model_meta_val_str(model.get(), "general.architecture",
                                                       architecture, sizeof(architecture));
        const auto * vocab = llama_model_get_vocab(model.get());
        const auto start = llama_model_decoder_start_token(model.get());
        if (arch_len < 0 || static_cast<size_t>(arch_len) >= sizeof(architecture) ||
            std::string_view(architecture, static_cast<size_t>(arch_len)) != "cohere_asr_v2" ||
            llama_model_n_ctx_train(model.get()) < context_size || llama_model_n_embd_inp(model.get()) <= 0 ||
            !vocab || start < 0 || start >= llama_vocab_n_tokens(vocab)) {
            lexis::fail(LEXIS_INVALID, "Incompatible Cohere decoder");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = static_cast<uint32_t>(context_size);
        // Note: llama-context.cpp overrides n_outputs_max to n_batch for encoder-decoder models.
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx || !llama_get_memory(ctx.get()) ||
            llama_n_ctx(ctx.get()) < static_cast<uint32_t>(context_size) ||
            llama_n_batch(ctx.get()) < static_cast<uint32_t>(context_size)) {
            lexis::fail(LEXIS_ERROR, "Cannot allocate full Cohere decoder context");
        }
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch) lexis::fail(LEXIS_ERROR, "Cannot allocate Cohere batch");

        auto ap = mtmd_context_params_default();
        ap.use_gpu = true;
        ap.n_threads = threads;
        ap.print_timings = ap.warmup = false;
        audio.reset(mtmd_init_from_file(projector, model.get(), ap));
        if (!audio || mtmd_get_audio_sample_rate(audio.get()) != sample_rate) {
            lexis::fail(LEXIS_ERROR, "Cannot load 16 kHz Cohere audio encoder");
        }
    }

    void reset() {
        prefix_cache.clear();
        clear_bias();
        cached_pcm.clear();
        tokens.clear();
        text.clear();
        llama_synchronize(ctx.get());
        llama_batch_ext_clear(batch.get());
        llama_memory_clear(llama_get_memory(ctx.get()), true);
    }

    void clear_bias() {
        bias.clear();
        bias_active = false;
        bias_terms.clear();
        bias_scores = {};
    }

    // Consecutive previews carry the same terms, so keep their automaton.
    void prepare_bias(const lexis_asr_request & req) {
        const std::array<float, 3> scores{req.strength, req.start_score, req.depth_scaling};
        if (!std::all_of(scores.begin(), scores.end(),
                         [](float x) { return std::isfinite(x) && x >= 0.0f && x <= max_bias_param; }) ||
            (!req.terms && req.term_count)) {
            lexis::fail(LEXIS_INVALID, "Invalid Cohere term bias");
        }
        if (req.strength == 0.0f || !req.term_count) {
            // Disable biasing for this call while keeping any cached trie for retries/previews.
            bias_active = false;
            bias.restart();
            return;
        }
        bool same = (req.term_count == bias_terms.size() && scores == bias_scores);
        for (size_t i = 0; i < req.term_count; ++i) {
            const char * term = req.terms[i];
            if (!term || !*term) {
                lexis::fail(LEXIS_INVALID, "Invalid Cohere bias term");
            }
            const size_t len = bounded_len(term, max_term_bytes);
            if (len > max_term_bytes) {
                lexis::fail(LEXIS_INVALID, "Invalid Cohere bias term");
            }
            if (same && std::string_view(term, len) != bias_terms[i]) {
                same = false;
            }
        }
        if (same) {
            bias.restart();
            bias_active = bias.active();
            return;
        }
        std::vector<std::string> terms;
        terms.reserve(req.term_count);
        for (size_t i = 0; i < req.term_count; ++i) {
            terms.emplace_back(req.terms[i]);
        }
        clear_bias();
        const auto * vocab = llama_model_get_vocab(model.get());
        const auto prefixes = elision_prefixes(vocab);
        std::vector<lexis::ContextBiasingTree::Phrase> paths;
        for (const auto & term : terms) add_term(vocab, term, prefixes, paths);
        std::sort(paths.begin(), paths.end(), [](const auto & a, const auto & b) {
            if (a.tokens != b.tokens) return a.tokens < b.tokens;
            return a.unscored < b.unscored;
        });
        paths.erase(std::unique(paths.begin(), paths.end(), [](const auto & a, const auto & b) {
            return a.tokens == b.tokens && a.unscored == b.unscored;
        }), paths.end());
        bias.build(paths, req.strength, req.start_score, req.depth_scaling);
        bias_active = bias.active();
        bias_terms = std::move(terms);
        bias_scores = scores;
    }

    void encode(const lexis_asr_request & req, lexis_control control) {
        // A final packet can be shorter than one 20 ms frame. Only pad the
        // encoder input, so distinct recordings never share a cache key.
        std::array<float, min_samples> padded;
        const float * pcm = req.pcm;
        if (req.samples < min_samples) {
            padded.fill(0.0f);
            std::copy_n(req.pcm, req.samples, padded.begin());
            pcm = padded.data();
        }
        mtmd::bitmap_ptr bitmap(mtmd_bitmap_init_from_audio(std::max(req.samples, min_samples), pcm));
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const mtmd_input_part part{nullptr, bitmap.get()};
        const mtmd_input_part * parts[]{&part};
        if (!bitmap || !chunks || mtmd_tokenize_from_parts(audio.get(), chunks.get(), parts, 1, false) != 0 ||
            mtmd_input_chunks_size(chunks.get()) != 1) {
            lexis::fail(LEXIS_ERROR, "Cannot prepare a single Cohere audio segment");
        }
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), 0);
        if (!chunk || mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            lexis::fail(LEXIS_ERROR, "Missing Cohere audio segment");
        }
        const size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
        if (rows == 0 || rows > llama_n_batch(ctx.get())) {
            lexis::fail(LEXIS_INVALID, "Cohere audio length outside encoder bounds");
        }
        lexis::check(control);
        if (mtmd_encode_chunk(audio.get(), chunk) != 0) {
            lexis::fail(LEXIS_ERROR, "Cohere audio encoding failed");
        }
        lexis::check(control);
        const auto * embeddings = mtmd_get_output_embd(audio.get());
        if (!embeddings) lexis::fail(LEXIS_ERROR, "Missing Cohere audio embeddings");
        const auto width = static_cast<size_t>(llama_model_n_embd_inp(model.get()));
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < rows; ++i) {
            const llama_embd row{embeddings + i * width, 1, width};
            const auto idx = llama_batch_ext_add_embd(batch.get(), 0, row);
            const auto pos = static_cast<llama_pos>(i);
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
                lexis::fail(LEXIS_ERROR, "Cannot prepare Cohere encoder batch");
            }
        }
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get());
        if (rc != 0) {
            // llama_process returns 2 when aborted via the abort callback.
            if (rc == 2) {
                lexis::check(control);
                lexis::fail(LEXIS_CANCELLED, "Request cancelled");
            }
            lexis::fail(LEXIS_ERROR, "Cohere encoder state transfer failed");
        }
        lexis::check(control);
        cached_pcm.assign(req.pcm, req.pcm + req.samples);
    }

    void add(llama_token token, size_t position, bool logits) {
        const auto idx = llama_batch_ext_add_token(batch.get(), 0, token);
        const auto pos = static_cast<llama_pos>(position);
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
            (logits && !llama_batch_ext_set_output_logits(batch.get(), idx, true))) {
            lexis::fail(LEXIS_ERROR, "Cannot prepare Cohere decoder batch");
        }
    }

    static llama_token greedy(const float * scores, int32_t count) {
        if (!std::isfinite(scores[0])) {
            lexis::fail(LEXIS_ERROR, "Non-finite Cohere logits");
        }
        llama_token best = 0;
        float best_score = scores[0];
        for (int32_t i = 1; i < count; ++i) {
            const float score = scores[i];
            if (!std::isfinite(score)) {
                lexis::fail(LEXIS_ERROR, "Non-finite Cohere logits");
            }
            if (score > best_score) {
                best_score = score;
                best = i;
            }
        }
        return best;
    }

    const float * evaluate(lexis_control control) {
        lexis::check(control);
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            // llama_process returns 2 when aborted via the abort callback.
            if (rc == 2) {
                lexis::check(control);
                lexis::fail(LEXIS_CANCELLED, "Request cancelled");
            }
            lexis::fail(LEXIS_ERROR, "Cohere decode failed");
        }
        lexis::check(control);
        // The pinned API packs only marked rows in batch order. Synchronize
        // once here and consume the borrowed rows before the next evaluation.
        const auto * logits = llama_get_logits(ctx.get());
        if (!logits) lexis::fail(LEXIS_ERROR, "Missing Cohere logits");
        return logits;
    }

    lexis_asr_result decode(const lexis_asr_request & req, lexis_control control) {
        lexis::AbortGuard abort_guard(ctx.get(), control);
        lexis::check(control);
        if (!req.pcm || !req.samples || req.samples > max_samples || (!req.draft && req.draft_len)) {
            lexis::fail(LEXIS_INVALID, "Invalid Cohere decode request");
        }
        if (!std::all_of(req.pcm, req.pcm + req.samples, [](float x) {
                return std::isfinite(x) && std::abs(x) <= 1.0f;
            })) {
            lexis::fail(LEXIS_INVALID, "Expected normalized mono PCM");
        }
        const auto & prefix = prefix_cache.get(req, [&] {
            return make_prefix(model.get(), req.context, req.mode, req.language, req.max_tokens);
        });
        const auto * vocab = llama_model_get_vocab(model.get());
        const auto vocab_size = llama_vocab_n_tokens(vocab);
        if (vocab_size <= 0) lexis::fail(LEXIS_ERROR, "Empty Cohere vocabulary");
        const auto draft_len = std::min(req.draft_len, req.max_tokens);
        Tokens draft;
        if (draft_len) {
            draft.assign(req.draft, req.draft + draft_len);
            for (auto id : draft) {
                if (id < 0 || id >= vocab_size) {
                    lexis::fail(LEXIS_INVALID, "Invalid Cohere draft token");
                }
            }
        }
        tokens.clear();
        prepare_bias(req);
        const auto select = [&](const float * scores) {
            const auto best = greedy(scores, vocab_size);
            if (!bias_active) return best;
            // Cohere opens a silent segment with an empty word piece, then ends it.
            const bool silent = tokens.empty() && !has_letter_or_digit(vocab, best);
            return bias.select(scores, best, silent || llama_vocab_is_eog(vocab, best) ||
                                                 best == llama_vocab_eos(vocab));
        };

        // The pinned llama.cpp keeps encoder cross-attention state separately
        // from the decoder KV cache. Always discard the latter before prefill.
        const auto memory = llama_get_memory(ctx.get());
        llama_memory_clear(memory, false);
        const bool hit = cached_pcm.size() == req.samples &&
                         std::memcmp(cached_pcm.data(), req.pcm, req.samples * sizeof(float)) == 0;
        lexis::check(control);
        if (!hit) encode(req, control);

        // A single causal pass over prefix + draft[:-1] yields one prediction
        // per draft token. Without a draft, only the last prefix row is needed.
        const size_t predictions = std::max<size_t>(1, draft_len);
        llama_batch_ext_clear(batch.get());
        const auto add_prefix = [&](bool predict) {
            for (size_t i = 0; i + 1 < prefix.size(); ++i) add(prefix[i], i, false);
            add(prefix.back(), prefix.size() - 1, predict);
        };
        add_prefix(true);
        for (size_t i = 1; i < predictions; ++i) {
            add(draft[i - 1], prefix.size() + i - 1, true);
        }
        const auto * logits = evaluate(control);
        auto ended = [&] {
            return llama_vocab_is_eog(vocab, tokens.back()) || tokens.back() == llama_vocab_eos(vocab);
        };
        size_t verified = 0;
        for (size_t i = 0; i < predictions; ++i) {
            tokens.push_back(select(logits + i * vocab_size));
            if (i == draft_len || tokens.back() != draft[i]) break;
            ++verified;
            if (ended()) break;
        }

        // The last predicted token (accepted or replacement) is the next
        // decoder input. Remove rejected tokens at or beyond its position.
        size_t cropped = 0;
        const auto next_pos = [&] { return prefix.size() + tokens.size() - 1; };
        llama_batch_ext_clear(batch.get());
        if (!ended() && tokens.size() < req.max_tokens && tokens.size() < predictions) {
            cropped = predictions - tokens.size();
            if (!llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(next_pos()), -1)) {
                // Replay the retained history without repeating audio encoding.
                // The loop below appends the replacement exactly once and
                // evaluates this entire batch before sampling the next token.
                llama_memory_clear(memory, false);
                add_prefix(false);
                for (size_t i = 0; i + 1 < tokens.size(); ++i) add(tokens[i], prefix.size() + i, false);
            }
        }
        while (!ended() && tokens.size() < req.max_tokens) {
            add(tokens.back(), next_pos(), true);
            tokens.push_back(select(evaluate(control)));
            llama_batch_ext_clear(batch.get());
        }
        text = render(vocab, tokens);
        lexis::check(control);
        return {text.c_str(), text.size(), tokens.data(), tokens.size(), prefix.data(), prefix.size(),
                verified, cropped, ended(), hit};
    }
};

void lexis_cohere_get_limits(lexis_cohere_limits * out) noexcept {
    if (out) *out = {max_samples, max_tokens, static_cast<size_t>(context_size), max_context_bytes};
}

int lexis_cohere_open(const char * model, const char * mmproj, lexis_cohere ** out, lexis_error * error) noexcept {
    if (out) *out = nullptr;
    return lexis::guard(error, [&] {
        if (!out || !model || !*model || !mmproj || !*mmproj) {
            lexis::fail(LEXIS_INVALID, "Invalid Cohere model paths or output handle");
        }
        lexis::ensure_backend();
        *out = new lexis_cohere(model, mmproj);
    });
}

int lexis_cohere_validate(lexis_cohere * engine, const char * context, const char * mode,
                          const char * language, size_t budget, lexis_error * error) noexcept {
    return lexis::guard(error, [&] {
        if (!engine) lexis::fail(LEXIS_INVALID, "Missing Cohere engine");
        make_prefix(engine->model.get(), context, mode, language, budget);
    });
}

int lexis_cohere_decode(lexis_cohere * engine, const lexis_asr_request * request,
                        lexis_control control, lexis_asr_result * out, lexis_error * error) noexcept {
    if (out) *out = {};
    const int status = lexis::guard(error, [&] {
        if (!engine || !request || !out) lexis::fail(LEXIS_INVALID, "Missing Cohere request handle");
        *out = engine->decode(*request, control);
    });
    if (status != LEXIS_OK && engine) {
        // Never allow an interrupted/failed encode to leave a valid cache key.
        // Preserve the original status even if backend cleanup also fails.
        lexis_error cleanup{};
        lexis_cohere_reset(engine, &cleanup);
    }
    return status;
}

int lexis_cohere_reset(lexis_cohere * engine, lexis_error * error) noexcept {
    return lexis::guard(error, [&] {
        if (!engine) lexis::fail(LEXIS_INVALID, "Missing Cohere engine");
        engine->reset();
    });
}

void lexis_cohere_free(lexis_cohere * engine) noexcept {
    delete engine;
}
