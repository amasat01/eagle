#!/bin/sh
# Runs the door's host test programs against a built backend library and reports how many checks passed and failed.
# Usage: sh ci/conformance.sh <folder holding the built backend library> [build folder]
#   CC (default cc) and MAKE (default make) are the C compiler and make program.
# The library is copied under the door's own name into the build folder, so the folder it came from is only read. The
# programs under eagle/door/test link the door by that name, so they run on the library unchanged; the library's door
# version is read first, and a library whose version is not this tree's is refused by name before anything runs.
# A library that serves a device is refused too: its half of the suite needs the CUDA toolchain and a device (make device).
cd "$(dirname "$0")/.." || exit 2
ROOT=$PWD
[ -d "$1" ] || { echo "usage: sh ci/conformance.sh <backend library folder> [build folder]"; exit 2; }
CC=${CC:-cc}
MAKE=${MAKE:-make}
BUILD=${2:-$ROOT/build/conformance}
case $(uname -s) in Darwin) EXT=dylib ;; *) EXT=so ;; esac
set -- "$1"/lib*."$EXT"
[ -f "$1" ] && [ $# -eq 1 ] || { echo "RED: the folder holds not exactly one library of type .$EXT"; exit 2; }
mkdir -p "$BUILD" || exit 2
LIB=$BUILD/libeagle_door.$EXT
cp "$1" "$LIB" || exit 2
if [ "$EXT" = dylib ]; then
  install_name_tool -id "@rpath/libeagle_door.$EXT" "$LIB" || exit 2
else
  # The link records the library's own soname, so the same file must be found under it as well.
  soname=$(readelf -d "$LIB" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')
  [ -z "$soname" ] || ln -sf "$LIB" "$BUILD/$soname"
fi

# What the library says it is, against what this tree's header says the door is.
cat >"$BUILD/probe.c" <<'EOF'
#include "eagle/door/eg_door.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    struct eg_library_info info;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    if (eg_library_info(&info) != EG_OK) {
        printf("RED: eg_library_info refused\n");
        return 2;
    }
    if (info.abi_major != EG_DOOR_VERSION_MAJOR || info.abi_minor != EG_DOOR_VERSION_MINOR) {
        printf("RED: the library speaks eagle-door/%u.%u, this tree's door is eagle-door/%u.%u\n",
               info.abi_major, info.abi_minor, EG_DOOR_VERSION_MAJOR, EG_DOOR_VERSION_MINOR);
        return 3;
    }
    printf("door eagle-door/%u.%u, library %s\n", info.abi_major, info.abi_minor, info.name);
    /* DLPack device type 1 is kDLCPU: a host-only library. */
    return info.device_type == 1 ? 0 : 4;
}
EOF
"$CC" -std=c11 -I"$ROOT" -o "$BUILD/probe" "$BUILD/probe.c" -L"$BUILD" -leagle_door -Wl,-rpath,"$BUILD" || { echo "RED: the probe did not build"; exit 2; }
"$BUILD/probe"
case $? in
  0) ;;
  4) echo "RED: the library serves a device; its half of the suite needs the CUDA toolchain and a device (make device)"; exit 4 ;;
  *) exit 3 ;;
esac

# The host half: the programs that link the door and run its units, built with the library above standing in for the
# door's own build (make -o: that file is taken as current and never rebuilt).
cd eagle/door || exit 2
$MAKE -s -o "$LIB" OUT="$BUILD" CC="$CC" \
  "$BUILD/door_test" "$BUILD/libfixture_unit.so" "$BUILD/libfixture_wrong_size.so" "$BUILD/libfixture_no_block.so" "$BUILD/libfixture_v1_tag.so" "$BUILD/libfixture_alt.so" \
  "$BUILD/reverse_test" "$BUILD/libfixture_reverse.so" \
  "$BUILD/graph_reverse_test" "$BUILD/libfixture_graph.so" \
  "$BUILD/gemm_test" "$BUILD/libfixture_gemm.so" >"$BUILD/build.log" 2>&1 || { tail -5 "$BUILD/build.log"; echo "RED: the test programs did not build"; exit 2; }

pass=0; fail=0; programs=0; red=0
run() {
  name=$1; shift
  "$@" >"$BUILD/$name.log" 2>&1 || red=1
  p=$(grep -c '^PASS ' "$BUILD/$name.log"); f=$(grep -c '^FAIL ' "$BUILD/$name.log")
  echo "$name: $p passed, $f failed"
  pass=$((pass + p)); fail=$((fail + f)); programs=$((programs + 1))
}
run door_test "$BUILD/door_test" "$BUILD/libfixture_unit.so" "$BUILD/libfixture_wrong_size.so" "$BUILD/libfixture_no_block.so" "$BUILD/libfixture_v1_tag.so"
run reverse_test "$BUILD/reverse_test" "$BUILD/libfixture_reverse.so"
run graph_reverse_test "$BUILD/graph_reverse_test" "$BUILD/libfixture_graph.so" "$BUILD/libfixture_reverse.so"
run gemm_test "$BUILD/gemm_test" "$BUILD/libfixture_gemm.so"
echo "conformance: $programs programs, $pass checks passed, $fail failed"
[ "$fail" -eq 0 ] && [ "$red" -eq 0 ] && [ "$pass" -gt 0 ] || { echo "RED: conformance"; exit 1; }
