#!/usr/bin/env bash
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
#
# tests/packaging/check_consumer_flags.sh: an installed eagle hands a consumer what its headers require and nothing
# of eagle's or aether's own build flags.
#
# Installs aether, then eagle, into one scratch prefix with a distinctive -march, -Werror and warning set, configures a
# one-file consumer with a DIFFERENT -march, and reads the consumer's compile_commands.json: the libraries' -march,
# -O3, -Wall, -Wextra, -Wpedantic and -Werror must be absent, the consumer's -march present exactly once, and the language
# standard, the definitions and OpenMP present. Needs cmake and a C++23 compiler only.
#
# Usage: AETHER_SRC=<aether repository root> AETHER_FACTS_DIR=<dir holding raptor_facts.h> AETHER_INTEGERS_DIR=<dir holding raptor_integers.h> tests/packaging/check_consumer_flags.sh
# Override the two -march values with LIB_MARCH and CONSUMER_MARCH (the defaults suit arm64 and x86-64).
set -eu -o pipefail

: "${AETHER_SRC:?set AETHER_SRC to the aether repository root}"
: "${AETHER_FACTS_DIR:?set AETHER_FACTS_DIR to the directory holding raptor_facts.h}"
: "${AETHER_INTEGERS_DIR:?set AETHER_INTEGERS_DIR to the directory holding raptor_integers.h}"
repo=$(cd "$(dirname "$0")/../.." && pwd)

case "$(uname -m)" in
    arm64|aarch64) default_lib=armv8.2-a;  default_consumer=armv8.4-a ;;
    x86_64|amd64)  default_lib=x86-64-v2;  default_consumer=x86-64-v3 ;;
    *) echo "check_consumer_flags: no default -march pair for $(uname -m); set LIB_MARCH and CONSUMER_MARCH" >&2
       [ -n "${LIB_MARCH:-}" ] && [ -n "${CONSUMER_MARCH:-}" ] || exit 2 ;;
esac
lib_march=${LIB_MARCH:-$default_lib}
consumer_march=${CONSUMER_MARCH:-$default_consumer}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cmake -S "$AETHER_SRC" -B "$work/aether" -DAETHER_CPP_MODE=ON -DAETHER_FACTS_DIR="$AETHER_FACTS_DIR" -DAETHER_INTEGERS_DIR="$AETHER_INTEGERS_DIR" \
    -DAETHER_MARCH="$lib_march" -DAETHER_WARN_AS_ERR=ON -DCMAKE_INSTALL_PREFIX="$work/prefix" > "$work/aether.log"
cmake --install "$work/aether" > "$work/aether_install.log"
cmake -S "$repo" -B "$work/eagle" -DEAGLE_CPP_MODE=ON -DEAGLE_MARCH="$lib_march" -DEAGLE_WARN_AS_ERR=ON \
    -DCMAKE_PREFIX_PATH="$work/prefix" -DCMAKE_INSTALL_PREFIX="$work/prefix" > "$work/eagle.log"
cmake --install "$work/eagle" > "$work/eagle_install.log"

mkdir "$work/consumer"
cat > "$work/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(consumer LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(eagle CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE eagle::eagle)
CMAKE
printf '#include <eagle/typedefs.h>\nint main() { return 0; }\n' > "$work/consumer/main.cpp"
cmake -S "$work/consumer" -B "$work/consumer/build" -DCMAKE_PREFIX_PATH="$work/prefix" \
    -DCMAKE_CXX_FLAGS="-march=$consumer_march" > "$work/consumer.log"

# the consumer's compile line, one string
line=$(grep '"command"' "$work/consumer/build/compile_commands.json")
status=0
has() { printf '%s\n' "$line" | grep -Eq -- "(^|[ \"])$1( |\",?\$)"; }
need() { has "$1" || { echo "FAIL: missing $1"; status=1; }; }
refuse() { ! has "$1" || { echo "FAIL: leaked $1"; status=1; }; }

for flag in "-march=$lib_march" -O3 -Wall -Wextra -Wpedantic -Werror; do refuse "$flag"; done
count=$(printf '%s\n' "$line" | grep -oE -- '-march=[^ "]+' | wc -l | tr -d ' ')
[ "$count" = 1 ] || { echo "FAIL: $count -march flags, expected 1"; status=1; }
need "-march=$consumer_march"
need "-std=(c|gnu)\+\+(23|2b)"
need "-DAETHER_CPP_MODE=1"
need "-DAETHER_WARP_SIZE=[0-9]+"
need "-DEAGLE_CPU_ONLY=1"
need "-DEAGLE_BLOCKSIZE=[0-9]+"
need "-fopenmp(=libomp)?"

[ "$status" = 0 ] && echo "consumer flags: ok (library -march=$lib_march, consumer -march=$consumer_march)"
exit "$status"
