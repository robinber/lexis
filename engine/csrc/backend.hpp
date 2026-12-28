#ifndef LEXIS_BACKEND_HPP
#define LEXIS_BACKEND_HPP

#include "lexis_engine.h"
#include <cstdio>
#include <exception>
#include <stdexcept>

struct llama_context;

namespace lexis {
// Shared by both resident models. Initialized once before opening a model.
void ensure_backend();

// Passed to llama_set_abort_callback with a pointer to a lexis_control.
bool abort_callback(void * data) noexcept;

// Installs abort_callback on ctx for the scope when control.check is non-null.
struct AbortGuard {
    llama_context * ctx;
    const lexis_control control;

    AbortGuard(llama_context * context, lexis_control ctrl) noexcept;
    ~AbortGuard() noexcept;

    AbortGuard(const AbortGuard &) = delete;
    AbortGuard & operator=(const AbortGuard &) = delete;
    AbortGuard(AbortGuard &&) = delete;
    AbortGuard & operator=(AbortGuard &&) = delete;
};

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
