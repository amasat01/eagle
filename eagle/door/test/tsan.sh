#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# The door under the thread sanitizer: builds the host-only door (the groups core, host and absent of sources.txt, with
# their own flags), the fixture unit libraries and test/door_test.c, all with -fsanitize=thread, and runs the test.
# The threaded rows are the rows of door_test.c that start threads (through its start_thread, which prints a THREAD line
# naming the row). Exits non-zero on any sanitizer report, on a FAIL row, and on a threaded row that did not run; its
# last line says how many threaded rows ran and how many threads they started, and on macOS names the held-open form
# of the library churn row.
#
#   AETHER_INCLUDE=<aether include dir> INTEGERS_DIR=<integer header dir> FACTS=<facts header> sh test/tsan.sh
#
# AETHER_INCLUDE, INTEGERS_DIR, FACTS, DOOR_ROWS: as for the Makefile (DOOR_ROWS defaults to the door's own host rows).
# OUT: the build directory (default: build/tsan here). CC, CXX: the compilers (default: cc, c++); both take
# -fsanitize=thread on Linux and macOS, and the script reads no other path of the system.

door=$(cd "$(dirname "$0")/.." && pwd) || exit 1
root=$(cd "$door/../.." && pwd) || exit 1
cc=${CC:-cc}
cxx=${CXX:-c++}
out=${OUT:-$door/build/tsan}
rows=${DOOR_ROWS:-$door/test/rows/host/eagle_door_rows.h}
sanitize="-fsanitize=thread -g"
test -d "${AETHER_INCLUDE:?set AETHER_INCLUDE to the include directory of an installed aether}" || { echo "AETHER_INCLUDE: no directory $AETHER_INCLUDE"; exit 1; }
test -f "${INTEGERS_DIR:?set INTEGERS_DIR to the directory holding raptor_integers.h}/raptor_integers.h" || { echo "INTEGERS_DIR: no raptor_integers.h in $INTEGERS_DIR"; exit 1; }
test -f "${FACTS:?set FACTS to the facts header of the build}" || { echo "FACTS: no file $FACTS"; exit 1; }
test -f "$rows" || { echo "DOOR_ROWS: no file $rows"; exit 1; }
mkdir -p "$out" || exit 1

# One object per source of a host-only library; Context.cpp also reads the row header, as in the Makefile.
objects=""
for group in core host absent; do
    flags=$(sed -n "s/^flags $group //p" "$door/sources.txt")
    for source in $(sed -n "s/^$group //p" "$door/sources.txt"); do
        object="$out/$(echo "$source" | tr / _ | sed 's/\.cpp$/.o/')"
        extra=""
        [ "$source" = Context.cpp ] && extra="-include $rows"
        # shellcheck disable=SC2086 # the flags lines are word lists
        "$cxx" $flags $sanitize -include "$FACTS" -I"$root" -I"$AETHER_INCLUDE" -I"$INTEGERS_DIR" $extra -c "$door/$source" -o "$object" || exit 1
        objects="$objects $object"
    done
done

# The library exports the eg_* names of door.map, as the Makefile's does.
if [ "$(uname -s)" = Darwin ]; then
    sed -n 's/.*global: *\([^;]*\);.*/_\1/p' "$door/door.map" > "$out/door.exp"
    library="$out/libeagle_door.dylib"
    shared="-dynamiclib -Wl,-exported_symbols_list,$out/door.exp -Wl,-install_name,@rpath/libeagle_door.dylib"
else
    library="$out/libeagle_door.so"
    shared="-shared -Wl,--version-script=$door/door.map"
fi
# shellcheck disable=SC2086
"$cxx" $sanitize $shared -o "$library" $objects -pthread -ldl || exit 1

# The fixture unit library and the variants the test reads (FIXTURE_BLOCK in test/fixture_unit.c, the Makefile's names).
cflags="-std=c11 -O2 -ffp-contract=off -Wall -Wextra -pedantic -Werror -I$root $sanitize"
for fixture in unit:0 wrong_size:1 no_block:2 v1_tag:3 alt:4 other_major:5 lib_reserved:6; do
    # shellcheck disable=SC2086
    "$cc" $cflags -DFIXTURE_BLOCK="${fixture#*:}" -fPIC -shared -fvisibility=hidden -o "$out/libfixture_${fixture%:*}.so" \
        "$door/test/fixture_unit.c" || exit 1
done
# The same fixture unit built with 8-byte addresses (the Makefile's FIXTURE_WIDE).
# shellcheck disable=SC2086
"$cc" $cflags -DEG_TEST_ADDRESS_BYTES=8 -fPIC -shared -fvisibility=hidden -o "$out/libfixture_wide.so" \
    "$door/test/fixture_unit.c" || exit 1
# The same fixture unit built with int32 control planes (the Makefile's FIXTURE_INDEX32).
# shellcheck disable=SC2086
"$cc" $cflags -DEG_TEST_INDEX_BYTES=4 -fPIC -shared -fvisibility=hidden -o "$out/libfixture_index32.so" \
    "$door/test/fixture_unit.c" || exit 1
# shellcheck disable=SC2086
"$cc" $cflags -DEG_TEST_DIR="\"$door/test\"" -o "$out/door_test" "$door/test/door_test.c" -L"$out" -leagle_door \
    -Wl,-rpath,"$out" -lm -pthread || exit 1

log="$out/door_test.log"
# The lock-order detector is off by default on macOS, and there the locks the door takes through the system's C++
# library (an uninstrumented module) are not seen unless ignore_noninstrumented_modules is off: both are asked for, so
# a lock-order inversion is red on every system.
TSAN_OPTIONS="halt_on_error=0 second_deadlock_stack=1 detect_deadlocks=1 ignore_noninstrumented_modules=0" "$out/door_test" "$out/libfixture_unit.so" \
    "$out/libfixture_wrong_size.so" "$out/libfixture_no_block.so" "$out/libfixture_v1_tag.so" > "$log" 2>&1
status=$?

# The rows that start threads, read from the source: the function each start_thread call sits in.
awk '/^static [^=;]*[a-z_]+\(/ { row = $0; sub(/\(.*/, "", row); sub(/.*[ *]/, "", row) }
     /start_thread\(/ && !/define|start_thread_of/ { print row }' "$door/test/door_test.c" | sort -u > "$out/rows_expected"
sed -n 's/^THREAD  //p' "$log" | sort -u > "$out/rows_ran"
threads=$(grep -c '^THREAD  ' "$log")
missing=$(grep -vxFf "$out/rows_ran" "$out/rows_expected")
reports=$(grep -c '^WARNING: ThreadSanitizer' "$log")
fails=$(grep -c '^FAIL' "$log")

grep -A30 '^WARNING: ThreadSanitizer' "$log"
grep '^FAIL' "$log"
[ -z "$missing" ] || echo "threaded rows that did not run: $(echo $missing)"
# On macOS the sanitizer's runtime cannot see two threads open or close libraries at once, so the library churn row runs
# with the libraries held open (see check_unit_churn_amid_launch); the line says so.
form=""
[ "$(uname -s)" = Darwin ] && form="; unit churn row in its held-open form: libraries kept open by the main thread, the unsanitized stress row covers the real map and unmap"
summary="$(grep -c . "$out/rows_ran") of $(grep -c . "$out/rows_expected") threaded rows ran ($threads threads), $reports sanitizer report(s), $fails FAIL row(s), test exit $status$form"
if [ "$status" = 0 ] && [ "$reports" = 0 ] && [ "$fails" = 0 ] && [ -z "$missing" ]; then
    echo "PASS  $summary"
else
    echo "FAIL  $summary; the whole output: $log"
    exit 1
fi
