#include "backend.hpp"
#include <cstdio>
#include <llama.h>

namespace lexis {
namespace {
void error_only_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}
} // namespace

void ensure_backend() {
    // Initialize the global backend once for the lifetime of the process.
    // Skipping atexit teardown ensures a leaked handle or a detached thread
    // running inference during process exit cannot race with llama_backend_free().
    static const bool initialized = [] {
        llama_log_set(error_only_log, nullptr);
        llama_backend_init();
        return true;
    }();
    (void) initialized;
}

bool abort_callback(void * data) noexcept {
    const auto * control = static_cast<const lexis_control *>(data);
    if (!control || !control->check) return false;
    return control->check(control->data) != LEXIS_OK;
}

AbortGuard::AbortGuard(llama_context * context, lexis_control ctrl) noexcept
    : ctx(context), control(ctrl) {
    if (ctx && control.check) {
        llama_set_abort_callback(ctx, abort_callback, const_cast<lexis_control *>(&control));
    }
}

AbortGuard::~AbortGuard() noexcept {
    if (ctx && control.check) {
        llama_set_abort_callback(ctx, nullptr, nullptr);
    }
}
} // namespace lexis
