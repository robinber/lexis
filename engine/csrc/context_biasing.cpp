// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modified for Lexis. See context_biasing.h.
#include "context_biasing.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

namespace lexis {

namespace {

size_t next_power_of_two(size_t value) {
    size_t cap = 2;
    while (cap < value && cap <= std::numeric_limits<size_t>::max() / 2) {
        cap *= 2;
    }
    return cap;
}

float
position_score(int position, float start_score, float depth_scaling) {
    return position == 1 ? start_score : depth_scaling + std::log(static_cast<float>(position));
}

}  // namespace

int
ContextBiasingTree::find_child(int node, int token) const {
    const auto& next = nodes_[node].next;
    const auto it = std::lower_bound(
        next.begin(), next.end(), token,
        [](const std::pair<int, int>& entry, int key) { return entry.first < key; });
    if (it != next.end() && it->first == token)
        return it->second;
    return -1;
}

void
ContextBiasingTree::build(
    const std::vector<Phrase>& phrases, float start_score, float depth_scaling) {
    clear();
    if (!std::isfinite(start_score) || !std::isfinite(depth_scaling) ||
        start_score < 0.0f || depth_scaling < 0.0f ||
        start_score > kMaxBiasParam || depth_scaling > kMaxBiasParam) {
        return;
    }
    for (const Phrase& phrase : phrases) {
        const std::vector<int>& toks = phrase.tokens;
        if (toks.size() <= phrase.unscored)
            continue;
        int node = kRoot;
        for (size_t i = 0; i < toks.size(); ++i) {
            auto& children = nodes_[node].next;
            auto it = std::find_if(
                children.begin(), children.end(),
                [&](const std::pair<int, int>& entry) { return entry.first == toks[i]; });
            int child;
            if (it == children.end()) {
                if (nodes_.size() >= static_cast<size_t>(std::numeric_limits<int>::max())) {
                    clear();
                    return;
                }
                child = static_cast<int>(nodes_.size());
                nodes_.emplace_back();
                nodes_[node].next.emplace_back(toks[i], child);
            } else {
                child = it->second;
            }
            nodes_[child].scored = nodes_[child].scored || i >= phrase.unscored;
            node = child;
        }
        nodes_[node].is_end = true;
    }
    // Sort every adjacency list once before scoring and BFS so traversal and
    // binary lookup are deterministic and cache-friendly.
    for (Node& node : nodes_) {
        std::sort(node.next.begin(), node.next.end());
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
                child.token_score = position_score(child.depth, start_score, depth_scaling);
            }
            child.node_score = (fresh ? 0.0f : nodes_[cur].node_score) + child.token_score;
            if (!std::isfinite(child.token_score) || !std::isfinite(child.node_score)) {
                clear();
                return;
            }
            order.push_back(kv.second);
        }
    }
    if (!fill_fail()) {
        clear();
        return;
    }
    // Root children are already unique and sorted, with zero backoff.
    root_boost_.base = 0.0f;
    root_boost_.specials.clear();
    root_boost_.specials.reserve(nodes_[kRoot].next.size());
    for (const auto& kv : nodes_[kRoot].next) {
        root_boost_.specials.emplace_back(kv.first, nodes_[kv.second].token_score);
    }
    const size_t edges = nodes_.size() > 1 ? nodes_.size() - 1 : 1;
    seen_table_size_ = next_power_of_two(edges * 2);
}

bool
ContextBiasingTree::fill_fail() {
    nodes_[kRoot].fail = kRoot;
    std::deque<int> queue;
    for (const auto& kv : nodes_[kRoot].next) {
        nodes_[kv.second].fail = kRoot;
        queue.push_back(kv.second);
    }
    // Reset is_end failure links during the BFS so descendants of a finished
    // phrase never inherit a pre-reset suffix: "Claude Code" must not go on
    // to complete "Codex" or grant phantom continuation credit.
    while (!queue.empty()) {
        const int cur = queue.front();
        queue.pop_front();
        const int parent_fail = nodes_[cur].is_end ? kRoot : nodes_[cur].fail;
        for (const auto& kv : nodes_[cur].next) {
            const int tok = kv.first;
            const int child = kv.second;
            int f = parent_fail;
            while (f != kRoot && find_child(f, tok) < 0)
                f = nodes_[f].fail;
            const int candidate = find_child(f, tok);
            const int fail = (candidate >= 0 && candidate != child) ? candidate : kRoot;
            nodes_[child].fail = nodes_[child].is_end ? kRoot : fail;
            queue.push_back(child);
        }
    }
    for (size_t i = 1; i < nodes_.size(); ++i) {
        if (nodes_[i].is_end) {
            nodes_[i].backoff_w = 0.0f;
        } else {
            const float raw = nodes_[nodes_[i].fail].node_score - nodes_[i].node_score;
            if (!std::isfinite(raw))
                return false;
            // Clamp in case an unscored node falls back to a scored prefix of
            // another phrase, guaranteeing backoff_w <= 0 for every state.
            nodes_[i].backoff_w = std::min(0.0f, raw);
        }
    }
    return true;
}

void
ContextBiasingTree::step_boost_into(
    int state, StepBoost& out, std::vector<std::pair<int, uint32_t>>& seen_scratch,
    uint32_t& epoch) const {
    if (state <= kRoot || static_cast<size_t>(state) >= nodes_.size()) {
        out = root_boost_;
        return;
    }
    out.specials.clear();
    if (seen_scratch.size() < seen_table_size_ ||
        (seen_scratch.size() & (seen_scratch.size() - 1)) != 0) {
        seen_scratch.assign(seen_table_size_, {0, 0});
        epoch = 0;
    }
    if (epoch == std::numeric_limits<uint32_t>::max()) {
        for (auto& slot : seen_scratch)
            slot.second = 0;
        epoch = 1;
    } else {
        ++epoch;
    }
    const size_t mask = seen_scratch.size() - 1;
    auto insert_seen = [&](int tok) {
        size_t slot = (static_cast<uint32_t>(tok) * 2654435761u) & mask;
        while (seen_scratch[slot].second == epoch) {
            if (seen_scratch[slot].first == tok)
                return false;
            slot = (slot + 1) & mask;
        }
        seen_scratch[slot] = {tok, epoch};
        return true;
    };

    float acc = 0.0f;
    int cur = state;
    while (true) {
        for (const auto& kv : nodes_[cur].next) {
            if (insert_seen(kv.first))
                out.specials.emplace_back(kv.first, acc + nodes_[kv.second].token_score);
        }
        if (cur == kRoot)
            break;
        acc += nodes_[cur].backoff_w;
        cur = nodes_[cur].fail;
    }
    out.base = acc;  // off-trie tokens back off to root (+ unk_score 0)
}

ContextBiasingTree::StepBoost
ContextBiasingTree::step_boost(int state) const {
    if (state <= kRoot || static_cast<size_t>(state) >= nodes_.size())
        return root_boost_;
    StepBoost sb;
    std::vector<std::pair<int, uint32_t>> seen;
    uint32_t epoch = 0;
    step_boost_into(state, sb, seen, epoch);
    return sb;
}

int
ContextBiasingTree::advance(int state, int token) const {
    int cur = (state < 0 || static_cast<size_t>(state) >= nodes_.size()) ? kRoot : state;
    while (true) {
        const int child = find_child(cur, token);
        if (child >= 0)
            return child;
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
    if (!std::isfinite(strength) || !std::isfinite(start_score) || !std::isfinite(depth_scaling))
        return;
    if (strength <= 0.0f || start_score < 0.0f || depth_scaling < 0.0f)
        return;
    if (strength > ContextBiasingTree::kMaxBiasParam ||
        start_score > ContextBiasingTree::kMaxBiasParam ||
        depth_scaling > ContextBiasingTree::kMaxBiasParam) {
        return;
    }
    tree_.build(phrases, start_score, depth_scaling);
    if (!tree_.empty()) {
        strength_ = strength;
        max_bonus_ = position_score(1, start_score, depth_scaling) +
                     position_score(2, start_score, depth_scaling);
        boost_scratch_.specials.reserve(tree_.root_boost().specials.size() + 32);
        seen_scratch_.assign(tree_.seen_table_size(), {0, 0});
        seen_epoch_ = 0;
    }
}

void
TermBias::clear() {
    tree_.clear();
    boost_scratch_.base = 0.0f;
    boost_scratch_.specials.clear();
    seen_scratch_.clear();
    seen_epoch_ = 0;
    strength_ = 0.0f;
    max_bonus_ = 0.0f;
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
    const auto apply = [&](const ContextBiasingTree::StepBoost& boost) {
        const auto biased = [&](const std::pair<int, float>& special) {
            const float bonus = std::min(special.second - boost.base, max_bonus_);
            return scores[special.first] + strength_ * bonus;
        };
        int chosen = best;
        float top = scores[best];
        for (const auto& special : boost.specials) {
            if (special.first == best) {
                top = biased(special);
                break;
            }
        }
        for (const auto& special : boost.specials) {
            const float score = biased(special);
            if (std::isfinite(score) && score > top) {
                top = score;
                chosen = special.first;
            }
        }
        return chosen;
    };
    int chosen;
    if (node_ == ContextBiasingTree::kRoot) {
        chosen = apply(tree_.root_boost());
    } else {
        tree_.step_boost_into(node_, boost_scratch_, seen_scratch_, seen_epoch_);
        chosen = apply(boost_scratch_);
    }
    node_ = tree_.advance(node_, chosen);
    return chosen;
}

}  // namespace lexis
