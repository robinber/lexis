// Term biasing on synthetic tokens and logits, without a model.
#include "context_biasing.h"
#include "cohere_terms.hpp"

#include "cohere_prefix.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using lexis::ContextBiasingTree;
using lexis::TermBias;
constexpr int end = 0;
int failures = 0;

void expect(bool ok, const char * what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

// Model each byte as a token so that the two elisions have different lengths.
int32_t byte_tokens(const std::string & input, int * out, int32_t capacity) {
    if (input.size() > static_cast<size_t>(capacity)) return -1;
    for (const unsigned char ch : input) *out++ = ch;
    return static_cast<int32_t>(input.size());
}

void term_paths_keep_only_the_tokens_they_use() {
    const auto scored = [](int token) { return token >= 'a' && token <= 'z'; };
    const auto paths = lexis::cohere::term_paths({"/a", "!", "b"}, {}, byte_tokens, scored);
    const std::vector<ContextBiasingTree::Phrase> expected{
        {{'/', 'a'}, 1}, {{'\'', '/', 'a'}, 2}, {{0x99, '/', 'a'}, 2},
        {{'b'}, 0}, {{'\'', 'b'}, 1}, {{0x99, 'b'}, 1},
    };
    expect(paths.size() == expected.size(), "punctuation alone creates no path");
    if (paths.size() != expected.size()) return;
    size_t capacity = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        expect(paths[i].tokens == expected[i].tokens, "each form keeps its own tokens");
        expect(paths[i].unscored == expected[i].unscored, "only score letters after the elision");
        capacity += paths[i].tokens.capacity();
    }
    expect(capacity < lexis::cohere::context_size, "short forms do not retain full tokenizer buffers");
}

void term_paths_respect_tokenizer_bounds() {
    // The longer elision adds four byte tokens. Allow a full buffer and
    // reject a single extra token without using stale data from a prior form.
    const std::string term(lexis::cohere::context_size - 4, 'a');
    const auto scored = [](int) { return true; };
    const auto paths = lexis::cohere::term_paths({term}, {}, byte_tokens, scored);
    expect(paths.size() == 3 && paths.back().tokens.size() == term.size() + 1,
           "the longest elided form fits exactly");
    lexis_error error{};
    const int result = lexis::guard(&error, [&] {
        lexis::cohere::term_paths({term + "a"}, {}, byte_tokens, scored);
    });
    expect(result == LEXIS_INVALID, "an oversized elision invalidates the dictionary");
}

void term_path_preparation_stops_between_terms() {
    for (const auto reason : {LEXIS_CANCELLED, LEXIS_TIMEOUT}) {
        int status = LEXIS_OK;
        const lexis_control control{[](void * data) { return *static_cast<int *>(data); }, &status};
        bool started_next = false;
        auto tokenize = [&](const std::string & input, int * out, int32_t capacity) {
            if (input == "a") status = reason;
            if (input == "b") started_next = true;
            return byte_tokens(input, out, capacity);
        };
        lexis_error error{};
        const int result = lexis::guard(&error, [&] {
            lexis::cohere::term_paths({"a", "b"}, control, tokenize, [](int) { return true; });
        });
        expect(result == reason && !started_next, "stop before tokenizing the next term");
    }
}

int pick(TermBias & bias, const std::vector<float> & scores) {
    int best = 0;
    for (size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] > scores[best]) best = static_cast<int>(i);
    }
    return bias.select(scores.data(), best, best == end);
}

// Emit `token` whatever the bias.
void force(TermBias & bias, int token) {
    std::vector<float> scores(8, 0.0f);
    scores[token] = 100.0f;
    expect(pick(bias, scores) == token, "a certain token is kept");
}

void a_zero_strength_disables_every_bonus() {
    TermBias bias;
    for (const bool rebuilt : {false, true}) {
        if (rebuilt) {
            bias.build({{{1, 2, 3}}}, 2.0f, 1.0f, 1.0f);
            expect(bias.active(), "a positive strength is active");
        }
        bias.build({{{1, 2, 3}}}, 0.0f, 1.0f, 1.0f);
        expect(!bias.active(), "a zero strength is inactive");
        expect(pick(bias, {0, 1.0f, 0, 0, 1.0001f}) == 4, "no start bonus");
        force(bias, 1);
        expect(pick(bias, {0, 0, 1.0f, 0, 1.0001f}) == 4, "no continuation bonus");
        force(bias, 1);
        force(bias, 2);
        expect(pick(bias, {0, 0, 0, 1.0f, 1.0001f}) == 4, "no depth bonus");
    }
    bias.build({{{}}, {{4, 5}, 2}}, 2.0f, 1.0f, 1.0f);
    expect(!bias.active(), "terms without a scored token are inactive");
}

void bonuses_follow_the_position_in_the_term() {
    TermBias bias;
    bias.build({{{1, 2, 3}}}, 2.0f, 0.5f, 1.0f);
    expect(pick(bias, {0, 1.0f, 0, 0, 2.1f}) == 4, "start beyond its bonus");
    expect(pick(bias, {0, 1.0f, 0, 0, 1.9f}) == 1, "start within its bonus");
    // 2 * (1 + ln 2) for the token, plus 1 already earned by the first.
    expect(pick(bias, {0, 0, 1.0f, 0, 5.3f}) == 2, "continuation within its bonus");
    bias.restart();
    force(bias, 1);
    expect(pick(bias, {0, 0, 1.0f, 0, 5.5f}) == 4, "continuation beyond its bonus");
    expect(pick(bias, {0, 0, 1.0f, 0, 1.1f}) == 4, "an abandoned match earns nothing");
}

void a_long_match_does_not_force_the_rest_of_the_term() {
    TermBias bias;
    bias.build({{{1, 2, 3, 4, 5}}}, 2.0f, 0.5f, 1.0f);
    // The second token earns 2 * (0.5 + 1 + ln 2), about 4.386. Later ones earn no more.
    for (const int token : {1, 2, 3}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 1.0f, 0, 5.3f}) == 4, "the fourth token within the cap");
    expect(pick(bias, {0, 0, 0, 0, 0, 1.0f, 5.3f}) == 5, "the fifth token within the cap");
    for (const int token : {1, 2, 3}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 1.0f, 0, 5.5f}) == 6, "the fourth token beyond the cap");
    for (const int token : {1, 2, 3, 4}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 0, 1.0f, 5.5f}) == 6, "the fifth token beyond the cap");
}

void unscored_tokens_only_locate_a_term() {
    TermBias bias;
    bias.build({{{5, 1, 2}, 1}}, 2.0f, 1.0f, 1.0f);
    expect(pick(bias, {0, 0, 0, 0, 1.1f, 1.0f}) == 4, "the separator has no bonus");
    expect(pick(bias, {0, 1.0f, 0, 0, 1.1f, 0}) == 4, "a term needs its separator");
    force(bias, 5);
    expect(pick(bias, {0, 1.0f, 0, 0, 2.9f, 0}) == 1, "the first scored token has the start bonus");
}

void the_end_is_decided_on_unbiased_scores() {
    TermBias bias;
    bias.build({{{1, 2}}}, 5.0f, 1.0f, 1.0f);
    expect(pick(bias, {1.0f, 0.9f, 0, 0}) == end, "no term after the end");
}

void an_unbiased_choice_still_locates_a_term() {
    TermBias bias;
    bias.build({{{5, 1}, 1}}, 2.0f, 1.0f, 1.0f);
    const std::vector<float> opening{0, 0, 0, 0, 0, 1.0f};
    expect(bias.select(opening.data(), 5, true) == 5, "the opening separator is kept");
    expect(pick(bias, {0, 1.0f, 0, 0, 2.9f, 0}) == 1, "the term follows its separator");
}

void a_failed_match_falls_back_to_its_longest_suffix() {
    TermBias bias;
    bias.build({{{1, 2, 3}}, {{2, 4}}}, 2.0f, 0.0f, 1.0f);
    force(bias, 1);
    force(bias, 2);
    expect(pick(bias, {0, 0, 0, -9.0f, 1.0f, 4.0f}) == 4, "the suffix term continues");
}

void a_finished_term_leaves_no_partial_match() {
    TermBias bias;
    bias.build({{{1, 2}}, {{2, 3}}, {{1, 2, 4, 5}}}, 2.0f, 0.5f, 1.0f);
    for (const int token : {1, 2}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 1.0f, 0, 0, 1.1f}) == 6, "its tail starts no other term");
    for (const int token : {1, 2}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 1.0f, 0, 2.1f}) == 6, "a longer term starts over");
    for (const int token : {1, 2}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 1.0f, 0, 1.9f}) == 4, "a longer term can still follow");
    // Advancing into the continuation must not pick up a pre-reset suffix from [2, 3].
    ContextBiasingTree tree;
    tree.build({{{1, 2}}, {{2, 3}}, {{1, 2, 4, 5}}}, 0.5f, 1.0f);
    int state = ContextBiasingTree::kRoot;
    for (const int token : {1, 2, 4}) state = tree.advance(state, token);
    expect(tree.step_boost(state).base <= 0.0f, "continuation base is non-positive");
}

void descendant_of_finished_term_keeps_positive_continuation_boost() {
    // P1=[1,2,3], P2=[1,2,3,4,5], P3=[2,3,4], P4=[2,3,4,6]
    const std::vector<ContextBiasingTree::Phrase> phrases{
        {{1, 2, 3}}, {{1, 2, 3, 4, 5}}, {{2, 3, 4}}, {{2, 3, 4, 6}}};
    constexpr float strength = 2.0f;
    constexpr float start_score = 1.0f;
    constexpr float depth_scaling = 1.0f;

    ContextBiasingTree tree;
    tree.build(phrases, start_score, depth_scaling);
    int state = ContextBiasingTree::kRoot;
    for (const int token : {1, 2, 3, 4}) state = tree.advance(state, token);
    const auto boost = tree.step_boost(state);
    expect(boost.base <= 0.0f, "descendant backoff base is non-positive");

    bool saw_five = false;
    bool saw_six = false;
    float five_delta = 0.0f;
    for (const auto& kv : boost.specials) {
        if (kv.first == 5) {
            saw_five = true;
            five_delta = strength * (kv.second - boost.base);
        }
        if (kv.first == 6) {
            saw_six = true;
        }
    }
    const float expected_five = strength * ((depth_scaling + std::log(2.0f)) + start_score);
    expect(saw_five, "token 5 keeps its continuation entry");
    expect(std::fabs(five_delta - expected_five) < 1e-4f, "token 5 boost matches ~+5.386");
    expect(!saw_six, "token 6 gets no phantom continuation credit from P4");

    TermBias bias;
    bias.build(phrases, strength, start_score, depth_scaling);
    for (const int token : {1, 2, 3, 4}) force(bias, token);
    expect(pick(bias, {0, 0, 0, 0, 0, 1.0f, 0, 6.2f}) == 5, "token 5 wins within ~+5.386 boost");
    bias.restart();
    for (const int token : {1, 2, 3, 4}) force(bias, token);
    // Keep 7 above token 5's boosted score (~5.386) so only a phantom boost on 6 could beat 7.
    expect(pick(bias, {0, 0, 0, 0, 0, 0, 9.99f, 10.0f}) == 7, "token 6 has no phantom boost");
}

void root_boost_and_deterministic_tie_breaking() {
    ContextBiasingTree tree;
    tree.build({{{5, 1}}, {{2, 3}}, {{4, 6}}, {{2, 7}}}, 1.5f, 0.5f);
    const auto& cached = tree.root_boost();
    const auto fresh = tree.step_boost(ContextBiasingTree::kRoot);
    expect(cached.base == fresh.base && cached.base == 0.0f, "root boost base matches");
    expect(cached.specials == fresh.specials, "root boost specials match step_boost(kRoot)");
    expect(cached.specials.size() == 3 &&
               cached.specials[0].first == 2 &&
               cached.specials[1].first == 4 &&
               cached.specials[2].first == 5,
           "root boost entries are sorted");

    TermBias bias;
    bias.build({{{5, 1}}, {{2, 3}}, {{4, 6}}}, 1.0f, 1.5f, 0.5f);
    // Equal scores on tokens 2, 4, 5 with an off-trie best (6): sorted order
    // deterministically picks the lowest tied boosted token (2).
    const std::vector<float> scores{0, 0, 1.0f, 0, 1.0f, 1.0f, 1.0f};
    expect(bias.select(scores.data(), 6, false) == 2, "tie breaks deterministically to token 2");

    // Mixed unscored/scored prefixes: backoff_w must remain <= 0.
    ContextBiasingTree mixed;
    mixed.build({{{6, 5, 1}, 2}, {{5, 9}, 0}}, 1.0f, 1.0f);
    const int s = mixed.advance(mixed.advance(ContextBiasingTree::kRoot, 6), 5);
    expect(mixed.step_boost(s).base <= 0.0f, "mixed unscored/scored backoff is non-positive");
}

void only_a_validated_prefix_with_the_same_inputs_can_be_reused() {
    lexis::cohere::PrefixCache cache;
    lexis_asr_request req{};
    std::string context = "one";
    req.context = context.c_str();
    req.mode = "clean";
    req.language = "ab";
    req.max_tokens = 1;

    int builds = 0;
    const auto get = [&]() {
        return cache.get(req, [&] {
            if (req.max_tokens > 2) lexis::fail(LEXIS_CONTEXT, "synthetic overflow");
            return std::vector<int32_t>{++builds};
        }).front();
    };
    expect(get() == 1, "build a prefix for the first request");
    req.context = "one";
    expect(get() == 1, "reuse equal input from different storage");
    context[0] = 'd';
    req.context = context.c_str();
    expect(get() == 2, "the cache owns its prior context");
    req.mode = "verbatim";
    expect(get() == 3, "rebuild after changing mode");
    req.language = "cd";
    expect(get() == 4, "rebuild after changing language");
    req.max_tokens = 2;
    expect(get() == 5, "a different budget must be validated");
    req.max_tokens = 3;
    lexis_error error{};
    expect(lexis::guard(&error, get) == LEXIS_CONTEXT, "reject overflow even on equal text");
    req.max_tokens = 2;
    expect(get() == 6, "a failed rebuild keeps no reusable prefix");

    req.context = "other";
    const int cancelled = lexis::guard(&error, [&] {
        cache.get(req, []() -> std::vector<int32_t> { lexis::fail(LEXIS_CANCELLED, "cancelled"); });
    });
    expect(cancelled == LEXIS_CANCELLED, "propagate an interrupted preparation");
    req.context = context.c_str();
    expect(get() == 7, "a cancelled replacement invalidates the prior prefix");
    cache.clear();
    expect(get() == 8, "the next session must rebuild even an identical prefix");
}

void extreme_and_non_finite_parameters_are_rejected() {
    const std::vector<ContextBiasingTree::Phrase> phrases{{{1, 2, 3}}};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float max_f = std::numeric_limits<float>::max();

    for (const float bad : {nan, inf, -inf, -0.1f, max_f, 100.1f}) {
        TermBias bias;
        bias.build(phrases, bad, 1.0f, 1.0f);
        expect(!bias.active(), "bad strength rejected");
        bias.build(phrases, 1.0f, bad, 1.0f);
        expect(!bias.active(), "bad start_score rejected");
        bias.build(phrases, 1.0f, 1.0f, bad);
        expect(!bias.active(), "bad depth_scaling rejected");

        ContextBiasingTree tree;
        tree.build(phrases, bad, 1.0f);
        expect(tree.empty(), "tree rejects bad start_score");
        tree.build(phrases, 1.0f, bad);
        expect(tree.empty(), "tree rejects bad depth_scaling");
    }

    TermBias boundary;
    boundary.build(phrases, 100.0f, 100.0f, 100.0f);
    expect(boundary.active(), "boundary finite parameter 100.0 is accepted");
}

} // namespace

int main() {
    term_paths_keep_only_the_tokens_they_use();
    term_paths_respect_tokenizer_bounds();
    term_path_preparation_stops_between_terms();
    a_zero_strength_disables_every_bonus();
    bonuses_follow_the_position_in_the_term();
    a_long_match_does_not_force_the_rest_of_the_term();
    unscored_tokens_only_locate_a_term();
    the_end_is_decided_on_unbiased_scores();
    an_unbiased_choice_still_locates_a_term();
    a_failed_match_falls_back_to_its_longest_suffix();
    a_finished_term_leaves_no_partial_match();
    descendant_of_finished_term_keeps_positive_continuation_boost();
    root_boost_and_deterministic_tie_breaking();
    only_a_validated_prefix_with_the_same_inputs_can_be_reused();
    extreme_and_non_finite_parameters_are_rejected();
    return failures == 0 ? 0 : 1;
}
