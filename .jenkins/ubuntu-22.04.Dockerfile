# syntax=docker/dockerfile:1

FROM ubuntu:22.04

LABEL org.opencontainers.image.source="https://github.com/marco-compiler/marco"

# Install compilation dependencies.
RUN apt update -y && \
    apt install -y build-essential gfortran ninja-build lld mold cmake ccache \
    git python3-pip python3-venv libxml2-dev libtinfo-dev wget doxygen libasan6

# Create a Python virtual environment.
COPY ./setup_venv.sh /tmp/
RUN chmod +x /tmp/setup_venv.sh && /tmp/setup_venv.sh

# Install LLVM.
ARG LLVM_BUILD_TYPE=Release
ARG LLVM_ENABLE_ASSERTIONS=OFF
ARG LLVM_SANITIZER=""
ARG LLVM_BUILD_LLVM_DYLIB=OFF
ARG LLVM_LINK_LLVM_DYLIB=OFF

ARG LLVM_COMMIT
COPY ./install_llvm.sh /tmp/

RUN --mount=type=secret,id=LLVM_PARALLEL_COMPILE_JOBS,env=LLVM_PARALLEL_COMPILE_JOBS \
    --mount=type=secret,id=LLVM_PARALLEL_LINK_JOBS,env=LLVM_PARALLEL_LINK_JOBS \
    test -n "$LLVM_COMMIT" && \
    chmod +x /tmp/install_llvm.sh && \
    cd /root && \
    /tmp/install_llvm.sh

# Install MARCO runtime libraries.
ARG MARCO_RUNTIME_BUILD_TYPE=Release

RUN apt update -y && \
    apt install -y libopenblas-dev=0.3.20+ds-1 \
    libsuitesparse-dev=1:5.10.1+dfsg-4build1 \
    libsundials-dev=5.8.0+dfsg-1build1

ARG MARCO_RUNTIME_COMMIT
COPY ./install_marco_runtime.sh /tmp/

RUN test -n "$MARCO_RUNTIME_COMMIT" && \
    chmod +x /tmp/install_marco_runtime.sh && \
    cd /root && \
    /tmp/install_marco_runtime.sh

# Reduce image size.
RUN apt clean && \
    rm -rf /var/lib/apt/lists/*
