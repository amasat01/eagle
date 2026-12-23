#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# The sample words of this tree: one of the N independent inputs is a sample; lane names an execution slot only.
# Two searches over the tracked files of the repository (pages under docs/ and the release history excluded):
#   (a) the retired names of the door and the unit record, which must not come back:
#         EG_UNIT_LANE, EG_STAGE_LANES, EG_REGIME_LANES, EG_GEMM_PER_LANE, lane_fanin, per_lane (as a whole word),
#         and an ``int64_t lanes;`` member in eg_door.h;
#   (b) the word lane as a quoted value or an order tag (``"lane"``, ``'lane'``, ``order::lane``), allowed only on the
#       lines listed below: arrays and case labels of the gemm test named lane that hold sample indices, renamed with the
#       tree's internal names.
# Prints each line it finds and exits 1 when either search finds one. Run from eagle/eagle/door.
#
#   sh test/sample_words.sh            the check
#   sh test/sample_words.sh --plant    plant each retired name in a copy of a header line and see the check go red
set -u
root=$(git rev-parse --show-toplevel) || exit 2
allowed='eagle/door/test/gemm_test.c:586:
eagle/door/test/gemm_test.c:712:
eagle/door/test/gemm_test.c:720:'
w='(^|[^A-Za-z0-9_])'
e='([^A-Za-z0-9_]|$)'
names="${w}(EG_UNIT_LANE|EG_STAGE_LANES|EG_REGIME_LANES|EG_GEMM_PER_LANE|lane_fanin|per_lane)${e}"

# The lines of git grep output (path:line:text) on stdin that hold a retired name.
retired() { grep -E "$names" || true; }

check() {
    found=$(cd "$root" && git grep -n -E "$names" -- . ':!docs' ':!CHANGELOG.md' ':!eagle/door/test/sample_words.sh')
    member=$(cd "$root" && git grep -n -E 'int64_t lanes;' -- eagle/door/eg_door.h)
    quoted=$(cd "$root" && git grep -n -E "[\"']lane[\"']|\\\\\"lane\\\\\"|order::lane|order::Lane" -- . ':!docs' ':!CHANGELOG.md' \
        ':!eagle/door/test/sample_words.sh' | while IFS= read -r line; do
            at=$(echo "$line" | cut -d: -f1-2):
            echo "$allowed" | grep -qxF "$at" || echo "$line"
        done)
    bad=0
    [ -z "$found" ] || { echo "RED: sample words: a retired name is back:"; echo "$found"; bad=1; }
    [ -z "$member" ] || { echo "RED: sample words: eg_graph_node states lanes, not n_samples:"; echo "$member"; bad=1; }
    [ -z "$quoted" ] || { echo "RED: sample words: the word lane as a value outside the allowed lines:"; echo "$quoted"; bad=1; }
    [ $bad -eq 0 ] && echo "sample words: GREEN (no retired name, no quoted lane outside the allowed lines)"
    return $bad
}

if [ "${1:-}" = "--plant" ]; then
    # each retired name, written as a header line would hold it, must be found by the search
    for planted in '#define EG_UNIT_LANE 0' '#define EG_STAGE_LANES 0' '#define EG_REGIME_LANES 0' '#define EG_GEMM_PER_LANE (-1)' \
                   '    int64_t lane_fanin;' '    int64_t per_lane;'; do
        hit=$(echo "x.h:1:$planted" | retired)
        [ -n "$hit" ] || { echo "RED: sample words plant: '$planted' was not found"; exit 1; }
    done
    for kept in '    int64_t samples_per_lane;' '#define EG_GRID_LANES 0' '    int32_t lanes;'; do
        hit=$(echo "x.h:1:$kept" | retired)
        [ -z "$hit" ] || { echo "RED: sample words plant: the slot word '$kept' was taken for a retired name"; exit 1; }
    done
    echo "sample words plant: GREEN (6 retired names found, 3 slot words left alone)"
    exit 0
fi
check
