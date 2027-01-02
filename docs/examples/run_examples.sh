#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
# Compile and run every EAGLE documentation example in its supported mode(s) and
# check the printed result against the committed expected output.
#
# This is the "tested cells" gate: the C++ shown in the tutorials/examples pages
# is literalinclude'd from these exact files, and this script proves they still
# compile and produce the documented output. CUDA-only examples (graph capture)
# are built with nvcc; dual-mode examples are built with BOTH nvcc (CUDA mode)
# and a C++ compiler with OpenMP (pure-C++ mode).
#
#   CONDA_PREFIX=<prefix-with-eagle+aether>  ./run_examples.sh
#
# Optional: EAGLE_SM_ARCH (default sm_61) to target another GPU; CXX (default g++)
# to name the C++ compiler, which must support OpenMP (on macOS, a Homebrew LLVM clang++).
set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${CONDA_PREFIX:?set CONDA_PREFIX to the env with eagle + aether installed}"
INC="-I${PREFIX}/include"
# AETHER_HAS_CUDA is normally propagated transitively through the aether::aether
# CMake target (an INTERFACE compile definition the installed CMake config carries);
# this script bypasses CMake entirely (raw nvcc on the headers), so it must supply
# it itself or every aether CUDA-only symbol (Stream, copyAsync, Array::upload/
# download(stream)) is invisible to the TU.
CUDA_DEF="-DAETHER_HAS_CUDA=1 -DEAGLE_BLOCKSIZE=256 -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 -DNDEBUG"
# The pure-C++ definitions are the ones the installed aether::aether and eagle::eagle
# targets carry; raw compiler lines must supply them, with the installed facts header.
CPP_DEF="-DEAGLE_CPU_ONLY=1 -DEAGLE_BLOCKSIZE=256 -DNDEBUG -DAETHER_CPP_MODE=1 -DAETHER_WARP_SIZE=32 -include raptor_facts.h"
CXX_BIN="${CXX:-g++}"
ARCH="${EAGLE_SM_ARCH:-sm_61}"
NVCC=(nvcc -std=c++20 -arch="${ARCH}" -Wno-deprecated-gpu-targets ${INC} ${CUDA_DEF} -Xcompiler -fPIE -Xcompiler -fopenmp)
GXX=("${CXX_BIN}" -std=c++23 -fopenmp -O2 ${INC} ${CPP_DEF})

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
fail=0

run_and_check() { # <label> <exe> <expected-file>
    local label="$1" exe="$2" expf="$3" out rc
    out="$("$exe")"; rc=$?
    if [[ $rc -ne 0 ]]; then echo "FAIL  ${label} (exit ${rc})"; fail=1; return; fi
    if [[ -f "$expf" ]] && ! diff <(printf '%s\n' "$out") "$expf" >/dev/null; then
        echo "FAIL  ${label} (output mismatch)"; echo "    got: ${out}"; fail=1; return
    fi
    echo "ok    ${label} : ${out}"
}

if command -v nvcc >/dev/null 2>&1; then
    for src in "$DIR"/[0-9]*.cu; do
        name="$(basename "${src%.cu}")"
        if "${NVCC[@]}" "$src" -o "$WORK/$name" 2> "$WORK/$name.log"; then
            run_and_check "CUDA ${name}" "$WORK/$name" "$DIR/${name}.cuda.expected.txt"
        else echo "FAIL  CUDA ${name} (compile)"; sed 's/^/    /' "$WORK/$name.log"; fail=1; fi
    done
else
    echo "SKIP  CUDA mode (no nvcc on PATH)"
fi

for src in "$DIR"/[0-9]*.cpp; do
    name="$(basename "${src%.cpp}")"
    if "${GXX[@]}" "$src" -o "$WORK/${name}_cpp" 2> "$WORK/${name}_cpp.log"; then
        run_and_check "C++  ${name}" "$WORK/${name}_cpp" "$DIR/${name}.cpp.expected.txt"
    else echo "FAIL  C++  ${name} (compile)"; sed 's/^/    /' "$WORK/${name}_cpp.log"; fail=1; fi
done

# The quickstart's pure-C++ program (eagle_demo.cpp at the repository root), shown on the quickstart page.
if "${GXX[@]}" "$DIR/../../eagle_demo.cpp" -o "$WORK/eagle_demo_cpp" 2> "$WORK/eagle_demo_cpp.log"; then
    run_and_check "C++  eagle_demo (quickstart)" "$WORK/eagle_demo_cpp" "$DIR/eagle_demo.cpp.expected.txt"
else echo "FAIL  C++  eagle_demo (compile)"; sed 's/^/    /' "$WORK/eagle_demo_cpp.log"; fail=1; fi

# The C4 embedding example, CPU arm only (no CUDA needed): host plugins loaded through
# eagle::cpu::PluginRegistry. It prints PASS and exits 0 when every check holds.
EMBED_SRC="$DIR/../../examples/cpp_embed_plugin"
if cmake -S "$EMBED_SRC" -B "$WORK/embed_cpu" -DEMBED_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="${CXX_BIN}" -DCMAKE_CXX_FLAGS="${INC}" \
        > "$WORK/embed_cpu.log" 2>&1 \
   && cmake --build "$WORK/embed_cpu" >> "$WORK/embed_cpu.log" 2>&1; then
    run_and_check "C++  cpp_embed_plugin (CPU)" "$WORK/embed_cpu/embedding_demo_cpu" ""
else echo "FAIL  C++  cpp_embed_plugin (CPU build)"; sed 's/^/    /' "$WORK/embed_cpu.log"; fail=1; fi

if [[ $fail -eq 0 ]]; then echo "ALL EXAMPLES PASSED"; else echo "SOME EXAMPLES FAILED"; exit 1; fi
