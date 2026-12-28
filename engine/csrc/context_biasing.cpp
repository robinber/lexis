// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modified for Lexis. See context_biasing.h.
#include "context_biasing.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <unordered_set>

namespace lexis {

void
ContextBiasingTree::build(
    const std::vector<Phrase>& phrases, float start_score, float depth_scaling) {
    nodes_.assign(1, Node{});  // root
    for (const Phrase& phrase : phrases) {
        const std::vector<int>& toks = phrase.tokens;
        if (toks.size() <= phrase.unscored)
            continue;
        int node = kRoot;
        for (size_t i = 0; i < toks.size(); ++i) {
            const auto it = nodes_[node].next.find(toks[i]);
            int child;
            if (it == nodes_[node].next.end()) {
                child = static_cast<int>(nodes_.size());
                nodes_.emplace_back();
                nodes_[node].next[toks[i]] = child;
            } else {
                child = it->second;
            }
            nodes_[child].scored = nodes_[child].scored || i >= phrase.unscored;
            node = child;
        }
        nodes_[node].is_end = true;
    }
    // Score top-down once every phrase end is known. A finished phrase keeps
    // its bonus, so a longer phrase that continues it starts over: otherwise
    // saying the short one would strongly suggest the long one.
    std::deque<int> order{kRoot};
    while (!order.empty()) {
        const int cur = order.front();
        order.pop_front();
        const bool fresh = nodes_[cur].is_end;
        for (const auto& kv : nodes_[cur].next) {
            Node& child = nodes_[kv.second];
            if (child.scored) {
                child.depth = fresh ? 1 : nodes_[cur].depth + 1;
                child.token_score =
                    child.depth == 1 ? start_score
                                     : depth_scaling + std::log(static_cast<float>(child.depth));
            }
            child.node_score = (fresh ? 0.0f : nodes_[cur].node_score) + child.token_score;
            order.push_back(kv.second);
        }
    }
    fill_fail();
}

void
ContextBiasingTree::fill_fail() {
    nodes_[kRoot].fail = kRoot;
    std::deque<int> queue;
    for (const auto& kv : nodes_[kRoot].next) {
        nodes_[kv.second].fail = kRoot;
        queue.push_back(kv.second);
    }
    while (!queue.empty()) {
        const int cur = queue.front();
        queue.pop_front();
        // Snapshot children first - we only read other nodes below, but keep it
        // explicit that nodes_ is not resized during the BFS.
        for (const auto& kv : nodes_[cur].next) {
            const int tok = kv.first;
            const int child = kv.second;
            int f = nodes_[cur].fail;
            while (f != kRoot && nodes_[f].next.find(tok) == nodes_[f].next.end())
                f = nodes_[f].fail;
            int fail = kRoot;
            auto fit = nodes_[f].next.find(tok);
            if (fit != nodes_[f].next.end() && fit->second != child)
                fail = fit->second;
            nodes_[child].fail = fail;
            queue.push_back(child);
        }
    }
    // A finished phrase leaves no partial match behind, not even its own tail:
    // "Claude Code" must not go on to complete "Codex".
    for (size_t i = 1; i < nodes_.size(); ++i) {
        if (nodes_[i].is_end)
            nodes_[i].fail = kRoot;
        else
            nodes_[i].backoff_w = nodes_[nodes_[i].fail].node_score - nodes_[i].node_score;
    }
}

ContextBiasingTree::StepBoost
ContextBiasingTree::step_boost(int state) const {
    StepBoost sb;
    std::unordered_set<int> seen;
    float acc = 0.0f;
    int cur = state;
    while (true) {
        for (const auto& kv : nodes_[cur].next) {
            if (seen.insert(kv.first).second)
                sb.specials.emplace_back(kv.first, acc + nodes_[kv.second].token_score);
        }
        if (cur == kRoot)
            break;
        acc += nodes_[cur].backoff_w;
        cur = nodes_[cur].fail;
    }
    sb.base = acc;  // off-trie tokens back off to root (+ unk_score 0)
    return sb;
}

int
ContextBiasingTree::advance(int state, int token) const {
    int cur = state;
    while (true) {
        auto it = nodes_[cur].next.find(token);
        if (it != nodes_[cur].next.end())
            return it->second;
        if (cur == kRoot)
            return kRoot;
        cur = nodes_[cur].fail;
    }
}

void
TermBias::build(
    const std::vector<ContextBiasingTree::Phrase>& phrases, float strength, float start_score,
    float depth_scaling) {
    clear();
    if (!(strength > 0.0f))
        return;
    tree_.build(phrases, start_score, depth_scaling);
    if (!tree_.empty())
        strength_ = strength;
}

void
TermBias::clear() {
    tree_.clear();
    strength_ = 0.0f;
    restart();
}

int
TermBias::select(const float* scores, int best, bool best_ends) {
    if (!active())
        return best;
    if (best_ends) {
        node_ = tree_.advance(node_, best);
        return best;
    }
    // A uniform base cannot change the ranking, so only apply the differences.
    const ContextBiasingTree::StepBoost boost = tree_.step_boost(node_);
    const auto biased = [&](const std::pair<int, float>& special) {
        return scores[special.first] + strength_ * (special.second - boost.base);
    };
    int chosen = best;
    float top = scores[best];
    for (const auto& special : boost.specials) {
        if (special.first == best)
            top = biased(special);
    }
    for (const auto& special : boost.specials) {
        const float score = biased(special);
        if (score > top) {
            top = score;
            chosen = special.first;
        }
    }
    node_ = tree_.advance(node_, chosen);
    return chosen;
}

}  // namespace lexis
