#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# tests/packaging/check_consumer_flags_cuda.sh: an installed CUDA-mode eagle hands a CUDA consumer what its headers require and nothing of eagle's or aether's own build flags.
#
# The CUDA-mode form of check_consumer_flags.sh: Installs aether, then eagle, into a scratch prefix in CUDA mode with a
# distinctive -march, -Werror and warning set, configures a one-file CUDA consumer (languages CXX and CUDA) with a DIFFERENT
# -march passed to the host compiler through nvcc, and reads the consumer's compile_commands.json: the libraries' -march, -O3,
# -Wall, -Wextra, -Wpedantic and -Werror must be absent from the nvcc line, the consumer's -march present exactly once, and
# the language standard, the definitions and OpenMP present. Needs cmake, nvcc and a host compiler nvcc takes.
#
# Usage: AETHER_SRC=<aether repository root> AETHER_FACTS_DIR=<dir holding the cuda raptor_facts.h> AETHER_INTEGERS_DIR=<dir holding raptor_integers.h> NVCC=<nvcc> tests/packaging/check_consumer_flags_cuda.sh
# Override the two -march values with LIB_MARCH and CONSUMER_MARCH, the host compiler with CUDAHOSTCXX and the
# consumer's device architecture with CUDA_ARCH (default 61).
set -eu -o pipefail

: "${AETHER_SRC:?set AETHER_SRC to the aether repository root}"
: "${AETHER_FACTS_DIR:?set AETHER_FACTS_DIR to the directory holding the cuda raptor_facts.h}"
: "${AETHER_INTEGERS_DIR:?set AETHER_INTEGERS_DIR to the directory holding raptor_integers.h}"
: "${NVCC:?set NVCC to the nvcc of the toolkit}"
repo=$(cd "$(dirname "$0")/../.." && pwd)

case "$(uname -m)" in
    arm64|aarch64) default_lib=armv8.2-a;  default_consumer=armv8.4-a ;;
    x86_64|amd64)  default_lib=x86-64-v2;  default_consumer=x86-64-v3 ;;
    *) echo "check_consumer_flags_cuda: no default -march pair for $(uname -m); set LIB_MARCH and CONSUMER_MARCH" >&2
       [ -n "${LIB_MARCH:-}" ] && [ -n "${CONSUMER_MARCH:-}" ] || exit 2 ;;
esac
lib_march=${LIB_MARCH:-$default_lib}
consumer_march=${CONSUMER_MARCH:-$default_consumer}
host_cxx=${CUDAHOSTCXX:-${CXX:-g++}}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cuda_flags="-DCMAKE_CUDA_COMPILER=$NVCC -DCMAKE_CUDA_HOST_COMPILER=$host_cxx"

cmake -S "$AETHER_SRC" -B "$work/aether" -DAETHER_CPP_MODE=OFF -DAETHER_FACTS_DIR="$AETHER_FACTS_DIR" -DAETHER_INTEGERS_DIR="$AETHER_INTEGERS_DIR" $cuda_flags \
    -DAETHER_MARCH="$lib_march" -DAETHER_WARN_AS_ERR=ON -DCMAKE_INSTALL_PREFIX="$work/prefix" > "$work/aether.log"
cmake --install "$work/aether" > "$work/aether_install.log"
cmake -S "$repo" -B "$work/eagle" -DEAGLE_CPP_MODE=OFF -DEAGLE_MARCH="$lib_march" -DEAGLE_WARN_AS_ERR=ON $cuda_flags \
    -DCMAKE_PREFIX_PATH="$work/prefix" -DCMAKE_INSTALL_PREFIX="$work/prefix" > "$work/eagle.log"
cmake --install "$work/eagle" > "$work/eagle_install.log"

mkdir "$work/consumer"
cat > "$work/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(consumer LANGUAGES CXX CUDA)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(eagle CONFIG REQUIRED)
add_executable(consumer main.cu)
target_link_libraries(consumer PRIVATE eagle::eagle)
CMAKE
printf '#include <eagle/typedefs.h>\n__global__ void hawkConsumerKernel() {}\nint main() { return 0; }\n' > "$work/consumer/main.cu"
# shellcheck disable=SC2086
cmake -S "$work/consumer" -B "$work/consumer/build" -DCMAKE_PREFIX_PATH="$work/prefix" $cuda_flags \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-61}" -DCMAKE_CUDA_FLAGS="-Xcompiler=-march=$consumer_march" > "$work/consumer.log"

# the consumer's nvcc line, one string
line=$(grep '"command"' "$work/consumer/build/compile_commands.json")
status=0
has() { printf '%s\n' "$line" | grep -Eq -- "(^|[ \"=,])$1( |\"|,|\$)"; }
need() { has "$1" || { echo "FAIL: missing $1"; status=1; }; }
refuse() { ! has "$1" || { echo "FAIL: leaked $1"; status=1; }; }

for flag in "-march=$lib_march" -O3 -Wall -Wextra -Wpedantic -Werror; do refuse "$flag"; done
count=$(printf '%s\n' "$line" | grep -oE -- '-march=[^ ",]+' | wc -l | tr -d ' ')
[ "$count" = 1 ] || { echo "FAIL: $count -march flags, expected 1"; status=1; }
need "-march=$consumer_march"
need "-std=(c|gnu)\+\+(20|23|2b)"
need "-DAETHER_HAS_CUDA=1"
need "-DAETHER_WARP_SIZE=[0-9]+"
need "-DEAGLE_BLOCKSIZE=[0-9]+"
need "-fopenmp(=libomp)?"

[ "$status" = 0 ] && echo "consumer flags (cuda): ok (library -march=$lib_march, consumer -march=$consumer_march)"
exit "$status"
