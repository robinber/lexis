#ifndef LEXIS_COHERE_TERMS_HPP
#define LEXIS_COHERE_TERMS_HPP

#include "backend.hpp"
#include "context_biasing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lexis::cohere {

constexpr int32_t context_size = 4096;

// Token paths of each written form: as a separate word, and right after common
// apostrophe elisions, where it is split otherwise. Leading separators and
// punctuation stay unscored, so a list of commands does not favour every slash.
template<typename Tokenize, typename Scored>
std::vector<ContextBiasingTree::Phrase> term_paths(const std::vector<std::string> & terms,
                                                  lexis_control control, Tokenize tokenize, Scored scored) {
    using Tokens = std::vector<int>;
    // One writable buffer for this build. Only the retained ranges are copied
    // into the paths, which can stay live together until the trie is built.
    Tokens scratch(context_size);
    auto tokenize_into_scratch = [&](const std::string & input) {
        check(control);
        const auto count = tokenize(input, scratch.data(), context_size);
        if (count < 0 || count > context_size) fail(LEXIS_INVALID, "Invalid Cohere bias term");
        return static_cast<size_t>(count);
    };

    struct ElisionPrefix {
        std::string text;
        Tokens tokens;
    };
    static constexpr std::array<const char *, 2> raw_prefixes{"x'", "x\xE2\x80\x99"};
    std::vector<ElisionPrefix> prefixes;
    prefixes.reserve(raw_prefixes.size());
    for (const char * raw : raw_prefixes) {
        std::string text(raw);
        const auto count = tokenize_into_scratch(text);
        if (count == 0) continue;
        Tokens tokens(scratch.begin(), scratch.begin() + count);
        const bool dup = std::any_of(prefixes.begin(), prefixes.end(),
                                     [&](const ElisionPrefix & existing) {
                                         return existing.tokens == tokens;
                                     });
        if (!dup) {
            prefixes.push_back({std::move(text), std::move(tokens)});
        }
    }

    std::vector<ContextBiasingTree::Phrase> paths;
    auto add_form = [&](const std::string & input, const Tokens & prefix) {
        const auto count = tokenize_into_scratch(input);
        if (count <= prefix.size() || !std::equal(prefix.begin(), prefix.end(), scratch.begin())) return;

        size_t first_scored = prefix.size();
        while (first_scored < count && !scored(scratch[first_scored])) ++first_scored;
        if (first_scored == count) return;

        // Keep only the final token of an elision as an unscored anchor.
        const size_t start = prefix.empty() ? 0 : prefix.size() - 1;
        paths.push_back({Tokens(scratch.begin() + start, scratch.begin() + count), first_scored - start});
    };
    for (const auto & term : terms) {
        add_form(term, {});
        for (const auto & prefix : prefixes) {
            add_form(prefix.text + term, prefix.tokens);
        }
    }
    check(control);
    return paths;
}

} // namespace lexis::cohere
#endif
