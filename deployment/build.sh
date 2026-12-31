#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LLAMA_SOURCE=${LLAMA_SOURCE:-$HOME/llama.cpp}
export LLAMA_BUILD=${LLAMA_BUILD:-$LLAMA_SOURCE/build/pc}
cuda=${CUDA_HOME:-/usr/local/cuda}
py=${PYTHON:-python3}
mkdir -p bin
if [[ ${1:-} != --model-only ]]; then
    (
        if [[ -n ${TVM_HOME:-} ]]; then
            export PYTHONPATH="$TVM_HOME/python:${PYTHONPATH:-}"
            export TVM_LIBRARY_PATH="$TVM_HOME/build"
        fi
        "${TVM_PYTHON:-$py}" -B -m e2e.build_tir
    )
    if [[ ${1:-} == --tir-only ]]; then exit 0; fi
    "$py" -B e2e/build_backend.py
    g++ -shared -fPIC -O3 -std=c++17 -I"$LLAMA_SOURCE/include" -I"$LLAMA_SOURCE/ggml/include" -I"$cuda/include" \
        e2e/session.cpp -Lbin -L"$cuda/lib64" -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base -lggml-cuda -lcudart -o bin/session.so
fi
PYTHONPATH="$LLAMA_SOURCE/gguf-py:${PYTHONPATH:-}" "$py" -B e2e/export.py
