#ifndef LEXIS_COHERE_PREFIX_HPP
#define LEXIS_COHERE_PREFIX_HPP

#include "backend.hpp"
#include "lexis_cohere.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lexis::cohere {

// Own both the key and the tokens. The C request is only borrowed for one call.
class PrefixCache {
    struct Entry {
        std::string context;
        std::string mode;
        std::string language;
        size_t budget;
        std::vector<int32_t> tokens;
    };
    std::optional<Entry> entry;

public:
    void clear() noexcept { entry.reset(); }

    template<typename Build>
    const std::vector<int32_t> & get(const lexis_asr_request & req, Build build) {
        if (!req.context || !req.mode || !req.language) {
            clear();
            fail(LEXIS_INVALID, "Invalid Cohere prefix");
        }
        // Keep the budget in the key so a change always rechecks available positions.
        // strcmp stops at the end of the bounded, previously validated string.
        if (entry && entry->budget == req.max_tokens &&
            std::strcmp(entry->context.c_str(), req.context) == 0 &&
            std::strcmp(entry->mode.c_str(), req.mode) == 0 &&
            std::strcmp(entry->language.c_str(), req.language) == 0) {
            return entry->tokens;
        }

        clear();
        auto tokens = build();
        entry = Entry{req.context, req.mode, req.language, req.max_tokens, std::move(tokens)};
        return entry->tokens;
    }
};

} // namespace lexis::cohere
#endif
