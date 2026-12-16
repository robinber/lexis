#include "backend.hpp"
#include <llama.h>

namespace lexis {
void ensure_backend() {
    // Initialize the global backend once for the lifetime of the process.
    // Skipping atexit teardown ensures a leaked handle or a detached thread
    // running inference during process exit cannot race with llama_backend_free().
    static const bool initialized = [] {
        llama_backend_init();
        return true;
    }();
    (void) initialized;
}
} // namespace lexis
