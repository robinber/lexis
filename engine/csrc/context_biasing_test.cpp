// Term biasing on synthetic logits, without a model.
#include "context_biasing.h"

#include <cstdio>
#include <vector>

namespace {

using lexis::TermBias;
constexpr int end = 0;
int failures = 0;

void expect(bool ok, const char * what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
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

void unscored_tokens_only_locate_a_term() {
    TermBias bias;
    bias.build({{{5, 1, 2}, 1}}, 2.0f, 1.0f, 1.0f);
    expect(pick(bias, {0, 0, 0, 0, 1.1f, 1.0f}) == 4, "the separator has no bonus");
    expect(pick(bias, {0, 1.0f, 0, 0, 1.1f}) == 4, "a term needs its separator");
    force(bias, 5);
    expect(pick(bias, {0, 1.0f, 0, 0, 2.9f}) == 1, "the first scored token has the start bonus");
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
    expect(pick(bias, {0, 1.0f, 0, 0, 2.9f}) == 1, "the term follows its separator");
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
}

} // namespace

int main() {
    a_zero_strength_disables_every_bonus();
    bonuses_follow_the_position_in_the_term();
    unscored_tokens_only_locate_a_term();
    the_end_is_decided_on_unbiased_scores();
    an_unbiased_choice_still_locates_a_term();
    a_failed_match_falls_back_to_its_longest_suffix();
    a_finished_term_leaves_no_partial_match();
    return failures == 0 ? 0 : 1;
}
