// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Aho-Corasick context-biasing trie for word boosting (shallow fusion).
//
// Copied from NeMo-Speech.cpp v0.4.0 (src/asr/decoders/context_biasing.*,
// https://github.com/NVIDIA/NeMo-Speech.cpp) and modified for Lexis: phrases
// can open with unscored tokens, the first scored token has its own score, a
// finished phrase starts afresh, and TermBias applies the tree to an encoder-decoder model
// with a capped bonus per token.
//
// Ported from NeMo's context_biasing.ContextGraph + GPUBoostingTreeModel:
// boost phrases are tokenized to subword ids and compiled into a token-level trie
// with Aho-Corasick fail links. During greedy RNNT decode, each step adds an
// additive bias to the joint logits and advances a per-stream state on every
// emitted (non-blank) token.
//
// Scoring, with i counted from the first scored token or the
// last finished phrase:
//   token_score(i)     = start_score                         (i == 0)
//                      = depth_scaling + ln(i+1)             (i > 0)
//   node_score         = sum of token_score from root or the last finished phrase
//   backoff_w(node)    = 0                                   (node is a phrase end - boost is
//   banked)
//                      = min(0, node_score(fail) - node_score) (otherwise - undoes a partial match; is_end fails reset to root)
// The per-token bias for token v from state s is the WFST score: follow fail
// links accumulating backoff_w until v has a forward arc, then add that arc's
// token_score (unk_score = 0 for tokens off the trie). This nets to zero for
// abandoned partial matches and is "banked" once a phrase completes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace lexis {

class ContextBiasingTree {
   public:
    static constexpr int kRoot = 0;
    static constexpr float kMaxBiasParam = 100.0f;

    // The first `unscored` tokens of a phrase, such as a word separator or an
    // apostrophe, only locate it.
    struct Phrase {
        std::vector<int> tokens;
        size_t unscored = 0;
    };

    void build(const std::vector<Phrase>& phrases, float start_score, float depth_scaling);

    void clear() {
        nodes_.assign(1, Node{});
        root_boost_ = StepBoost{};
        seen_table_size_ = 2;
    }
    bool empty() const { return nodes_.size() <= 1; }

    // Additive per-token bias from `state`, before the fusion alpha:
    //   base       applies to every token with no trie arc reachable from `state`
    //   specials   overrides specific tokens (token -> score)
    struct StepBoost {
        float base = 0.0f;
        std::vector<std::pair<int, float>> specials;
    };
    const StepBoost& root_boost() const { return root_boost_; }
    size_t seen_table_size() const { return seen_table_size_; }
    void step_boost_into(
        int state, StepBoost& out, std::vector<std::pair<int, uint32_t>>& seen_scratch,
        uint32_t& epoch) const;
    StepBoost step_boost(int state) const;

    // Aho-Corasick goto: state after emitting `token` from `state`.
    int advance(int state, int token) const;

   private:
    struct Node {
        float node_score = 0.0f;
        float token_score = 0.0f;
        float backoff_w = 0.0f;
        int depth = 0;  // scored tokens since the root or a finished phrase
        bool scored = false;
        bool is_end = false;
        int fail = kRoot;
        std::vector<std::pair<int, int>> next;  // sorted (token id, child node index)
    };
    std::vector<Node> nodes_{Node{}};  // nodes_[0] = root
    StepBoost root_boost_;
    size_t seen_table_size_ = 2;
    int find_child(int node, int token) const;
    bool fill_fail();
};

// Biased choice of one greedy decoder. A zero strength builds no tree, so it
// also disables the depth bonus, which does not scale with the scores above.
class TermBias {
   public:
    void build(
        const std::vector<ContextBiasingTree::Phrase>& phrases, float strength, float start_score,
        float depth_scaling);
    void clear();
    bool active() const { return strength_ > 0.0f; }

    // Forget the current match before another decode.
    void restart() { node_ = ContextBiasingTree::kRoot; }

    // The token to emit given the unbiased choice `best` among `scores`. As
    // NeMo does for the blank, `best_ends` (the end of the transcript, or
    // a silent segment) is decided on unbiased scores: a term never replaces it.
    int select(const float* scores, int best, bool best_ends);

   private:
    ContextBiasingTree tree_;
    ContextBiasingTree::StepBoost boost_scratch_;
    std::vector<std::pair<int, uint32_t>> seen_scratch_;
    uint32_t seen_epoch_ = 0;
    float strength_ = 0.0f;
    // Leaving a match refunds all it earned, so continuing it gains more with
    // every token. A greedy decoder cannot revisit the opening of a term: past
    // the second token, that gain would force the rest whatever was said.
    float max_bonus_ = 0.0f;
    int node_ = ContextBiasingTree::kRoot;
};

}  // namespace lexis
