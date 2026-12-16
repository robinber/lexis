#ifndef LEXIS_BACKEND_HPP
#define LEXIS_BACKEND_HPP

#include "lexis_engine.h"
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace lexis {
// Shared by both resident models. Initialized once before opening a model.
void ensure_backend();

struct failure final : std::runtime_error {
    int status;
    failure(int code, const char * reason) : std::runtime_error(reason), status(code) {}
};

[[noreturn]] inline void fail(int status, const char * reason) {
    throw failure(status, reason);
}

inline void check(lexis_control control) {
    if (!control.check) return;
    switch (control.check(control.data)) {
        case LEXIS_OK: return;
        case LEXIS_CANCELLED: fail(LEXIS_CANCELLED, "Request cancelled");
        case LEXIS_TIMEOUT: fail(LEXIS_TIMEOUT, "Deadline expired");
        default: fail(LEXIS_INVALID, "Invalid control status");
    }
}

// Convert failures without allocating memory in a catch handler.
template<class F>
int guard(lexis_error * error, F operation) noexcept {
    if (!error) return LEXIS_INVALID;
    error->message[0] = '\0';
    try {
        operation();
        return LEXIS_OK;
    } catch (const failure & e) {
        std::snprintf(error->message, sizeof(error->message), "%s", e.what());
        return e.status;
    } catch (const std::exception & e) {
        std::snprintf(error->message, sizeof(error->message), "%s", e.what());
    } catch (...) {
        std::snprintf(error->message, sizeof(error->message), "Unknown native engine failure");
    }
    return LEXIS_ERROR;
}
} // namespace lexis
#endif
