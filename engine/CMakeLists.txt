cmake_minimum_required(VERSION 3.24)
project(lexis_engine LANGUAGES C CXX)

get_property(is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT is_multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Both models are validated against this exact llama.cpp revision.
set(LLAMA_CPP_DIR "" CACHE PATH "Clean pinned llama.cpp checkout")
if(NOT EXISTS "${LLAMA_CPP_DIR}/.git")
    message(FATAL_ERROR "Set LLAMA_CPP_DIR to the pinned llama.cpp checkout")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT revision STREQUAL "6790357d4f99d81e3ead72b4e7f64e33467d6066")
    message(FATAL_ERROR "Unexpected llama.cpp revision: ${revision}")
endif()
# Upstream discovers model sources by glob, including untracked files.
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_DIR}"
    status --porcelain --untracked-files=all --ignored=matching
    OUTPUT_VARIABLE changes COMMAND_ERROR_IS_FATAL ANY)
if(NOT changes STREQUAL "")
    message(FATAL_ERROR "Use a pristine llama.cpp checkout and an out-of-tree build")
endif()
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ON CACHE BOOL "Use CUDA for ggml")
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_ACCELERATE OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

add_library(lexis_llama STATIC csrc/backend.cpp csrc/cohere.cpp csrc/context_biasing.cpp
    csrc/chat.cpp)
target_include_directories(lexis_llama PUBLIC csrc)
target_compile_options(lexis_llama PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(lexis_llama PRIVATE mtmd llama-common)

add_executable(lexis_bias_test EXCLUDE_FROM_ALL csrc/context_biasing_test.cpp csrc/context_biasing.cpp)
target_include_directories(lexis_bias_test PRIVATE csrc)
target_compile_options(lexis_bias_test PRIVATE -Wall -Wextra -Wpedantic)

# Cargo consumes these archives in linker order. Keep the CPU-only ABI build
# available for host diagnostics without requiring an installed CUDA toolkit.
set(archives lexis_llama mtmd vendor-hash vendor-wuffs llama-common
    llama-common-base cpp-httplib llama ggml ggml-cpu)
if(GGML_CUDA)
    list(APPEND archives ggml-cuda)
    find_package(CUDAToolkit REQUIRED)
    set(cuda_dir "${CUDAToolkit_LIBRARY_DIR}")
endif()
list(APPEND archives ggml-base)
string(REPLACE ";" "\n" archive_lines "${archives}")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/lexis-archives.txt" CONTENT "${archive_lines}\n")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/lexis-cuda.txt" CONTENT "${cuda_dir}\n")
