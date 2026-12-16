ARG LLAMA_CPP_COMMIT=6790357d4f99d81e3ead72b4e7f64e33467d6066
ARG LLAMA_CUDA_ARCH=121
FROM rust:1.100.0-bookworm@sha256:75d26c23c24cc6ea1cdabf0714a6bff8fd7bf3248716043fd7ae86dac7f41b94 AS rust

FROM rust AS workspace
WORKDIR /work
COPY Cargo.toml Cargo.lock ./
COPY server/ server/
COPY client/ client/
COPY search/ search/
COPY engine/ engine/
COPY resources/ resources/

FROM nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92 AS cuda-devel
# Pin the build tools as well as the CUDA SDK. Use the signed Ubuntu
# snapshot only, without upgrading the SDK from the NVIDIA apt source.
RUN rm -f /etc/apt/sources.list.d/* && \
    printf '%s\n' 'deb https://snapshot.ubuntu.com/ubuntu/20261101T000000Z/ noble main universe' \
        'deb https://snapshot.ubuntu.com/ubuntu/20261101T000000Z/ noble-updates main universe' > /etc/apt/sources.list && \
    apt-get update --error-on=any && apt-get install -y --no-install-recommends \
        ca-certificates cmake g++ git ninja-build && \
    rm -rf /var/lib/apt/lists/*
ARG LLAMA_CPP_COMMIT
WORKDIR /llama
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    git init && \
    git remote add origin https://github.com/ggml-org/llama.cpp.git && \
    git fetch --depth 1 origin "${LLAMA_CPP_COMMIT}" && \
    git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "$LLAMA_CPP_COMMIT"

FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04@sha256:c3fde347d52d578c84fd644bc177bc7ec333feaf11550d990da4084d7612e4c7 AS cuda-runtime

# Compile on the same Ubuntu release as the target. Stubs are for the
# linker only. The NVIDIA runtime supplies the real driver on the host.
FROM cuda-devel AS native-builder
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}" LEXIS_NATIVE_DIR=/build \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ARG LLAMA_CUDA_ARCH
ARG BUILD_JOBS=12
WORKDIR /work
COPY engine/CMakeLists.txt engine/
COPY engine/csrc/ engine/csrc/
RUN cmake -S engine -B "$LEXIS_NATIVE_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CPP_DIR=/llama -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$LLAMA_CUDA_ARCH" && \
    cmake --build "$LEXIS_NATIVE_DIR" --target lexis_llama --parallel "$BUILD_JOBS"
COPY --from=workspace /work/ /work/
RUN --mount=from=rust,source=/usr/local/rustup,target=/usr/local/rustup \
    --mount=from=rust,source=/usr/local/cargo/bin,target=/usr/local/cargo/bin \
    --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    cargo build --release --locked --features native-gpu -p lexis-server -j "$BUILD_JOBS" && \
    install -s target/release/lexis-server /usr/local/bin/lexis-server

# Resolve the version and architecture symlinks in the source stage.
FROM cuda-runtime AS cuda-libs
RUN mkdir /libs && cp -L /usr/local/cuda/lib64/libcudart.so.13 \
    /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13 /libs/

# Use the host driver. The three CUDA SONAMEs below are the server's only
# toolkit dependencies. Keep the corresponding notices with the libraries.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS native
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility NVIDIA_REQUIRE_CUDA="cuda>=13.0"
COPY --from=cuda-runtime /NGC-DL-CONTAINER-LICENSE /
COPY --from=cuda-runtime /usr/share/doc/cuda-cudart-13-0/ /usr/share/doc/cuda-cudart-13-0/
COPY --from=cuda-runtime /usr/share/doc/libcublas-13-0/ /usr/share/doc/libcublas-13-0/
COPY --from=cuda-libs /libs/ /usr/local/lib/
RUN ldconfig
COPY --from=native-builder /usr/local/bin/lexis-server /usr/local/bin/
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/lexis-server","--listen","0.0.0.0:8765"]
