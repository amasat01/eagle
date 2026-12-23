#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# The sample words of this tree: one of the N independent inputs is a sample; lane names an execution slot, a group's
# membership or a third thing only. Four searches over the tracked files of the repository (pages under docs/, the
# release history and the device sources of the other machine's part excluded):
#   1. IDENTIFIERS: every token holding the word lane (any case, but not plane), other than the bare words lane and
#      lanes themselves, is one row of test/slot_names.txt with its class and its meaning;
#   2. PHRASES that can only mean a sample are found nowhere: ``lane axis/axes/space/set/order/index/indices/label/
#      extent``, ``flat lane``, ``winning lane``, ``lowest lane``, ``lane trips``, ``lane chunks``, ``per-lane input/
#      output/read``;
#   3. BARE WORDS lane and lanes stand only in the files of test/slot_files.txt (every remaining bare use is a slot, a
#      group or a third meaning);
#   4. OLD WORDS: the retired names of the door and the unit record (EG_UNIT_LANE, EG_STAGE_LANES, EG_REGIME_LANES,
#      EG_GEMM_PER_LANE, lane_fanin, per_lane as a whole word, an ``int64_t lanes;`` member of eg_door.h) and the word
#      lane as a quoted value or an order tag (``"lane"``, ``'lane'``, ``order::lane``) are found nowhere.
# Prints each line it finds and exits 1 when a search finds one. Run from eagle/eagle/door.
#
#   sh test/sample_words.sh            the check
#   sh test/sample_words.sh --plant    plant a stale name for each search in a scratch folder and see the check go red
set -u
root=$(git rev-parse --show-toplevel) || exit 2
here="$root/eagle/door/test"

# The scanner: argument 1 the tree, 2 the list of file paths (relative to it), 3 slot_names.txt, 4 slot_files.txt. It prints
# one line per finding, "<search>: <path>:<line>: <text>".
scan() {
    perl -e '
use strict; use warnings;
my ($tree, $list, $names_file, $files_file) = @ARGV;
my (%names, %files);
open my $nf, "<", $names_file or die; while (<$nf>) { next if /^#/ or /^\s*$/; my ($id) = split " "; $names{$id} = 1 } close $nf;
open my $ff, "<", $files_file or die; while (<$ff>) { chomp; next if /^#/ or /^\s*$/; $files{$_} = 1 } close $ff;
my $phrase = qr/\blane[ -](?:axis|axes|space|set|order|index|indices|label|extent)|\b(?:flat|winning|lowest) lane\b|\blane (?:trips|chunks)\b|\bper-lane (?:input|output|read)/i;
my $retired = qr/(?:^|[^A-Za-z0-9_])(?:EG_UNIT_LANE|EG_STAGE_LANES|EG_REGIME_LANES|EG_GEMM_PER_LANE|lane_fanin|per_lane)(?:[^A-Za-z0-9_]|$)/;
my $quoted = qr/["\x27]lane["\x27]|order::[Ll]ane/;
open my $lf, "<", $list or die;
while (my $path = <$lf>) {
    chomp $path;
    open my $fh, "<", "$tree/$path" or next;
    binmode $fh;
    my $bare_seen = 0;
    while (my $line = <$fh>) {
        chomp $line;
        my $n = $.;
        next unless $line =~ /lane/i;
        while ($line =~ /([A-Za-z0-9_]*(?<![pP])lane[A-Za-z0-9_]*)/ig) {
            my $t = $1;
            if (lc($t) eq "lane" or lc($t) eq "lanes") { $bare_seen ||= $n; next }
            print "identifier: $path:$n: $t is not on slot_names.txt\n" unless $names{$t};
        }
        print "phrase: $path:$n: $line\n" if $line =~ $phrase;
        print "old word: $path:$n: $line\n" if $line =~ $retired or $line =~ $quoted or ($path eq "eagle/door/eg_door.h" and $line =~ /int64_t lanes;/);
    }
    print "bare word: $path:$bare_seen: the word lane stands in a file that is not on slot_files.txt\n" if $bare_seen and not $files{$path};
    close $fh;
}
' "$1" "$2" "$3" "$4"
}

# The tracked files the search reads: no pages, no history, no device sources (their part is the other machine's), no list.
tracked() {
    (cd "$root" && git ls-files) | grep -v -E '^docs/|^CHANGELOG\.md$|\.(svg|png|cu|cuh)$|/door_device_test\.c$|/sample_words\.sh$|/slot_(names|files)\.txt$'
}

check() {
    tmp=$(mktemp -d) || exit 2
    tracked > "$tmp/list"
    scan "$root" "$tmp/list" "$here/slot_names.txt" "$here/slot_files.txt" > "$tmp/found"
    rm -f "$tmp/list"
    if [ -s "$tmp/found" ]; then
        echo "RED: sample words:"
        cat "$tmp/found"
        rm -rf "$tmp"
        return 1
    fi
    rm -rf "$tmp"
    echo "sample words: GREEN (identifiers listed, no sample phrase, bare words in listed files only, no old word)"
}

if [ "${1:-}" = "--plant" ]; then
    tmp=$(mktemp -d) || exit 2
    : > "$tmp/names"; : > "$tmp/files"
    # one stale line per search; each must be found by its own search and by no other
    set -- 'identifier|int lane_set = 0;' 'identifier|#define EG_LANE_X 0' 'phrase|/* the lane axis of the launch */' \
           'phrase|/* the winning lane */' 'bare word|/* every lane of the launch */' 'old word|#define EG_UNIT_LANE 0' \
           'old word|    int64_t per_lane;' 'old word|const char* v = "lane";' 'old word|g.sum(x, aether::order::lane);'
    n=0
    for planted in "$@"; do
        want=${planted%%|*}; text=${planted#*|}
        printf '%s\n' "$text" > "$tmp/planted.c"
        echo planted.c > "$tmp/list"
        scan "$tmp" "$tmp/list" "$tmp/names" "$tmp/files" > "$tmp/found"
        grep -q "^$want:" "$tmp/found" || { echo "RED: sample words plant: '$text' was not found by the $want search"; rm -rf "$tmp"; exit 1; }
        n=$((n + 1))
    done
    # the slot words are left alone when listed
    printf '%s\n' 'static const int WARP_LANES = 32;' '    int32_t samples_per_lane;' '/* the lane grid: lanes times warps */' > "$tmp/kept.c"
    printf '%s\n' 'WARP_LANES slot a warp' 'samples_per_lane slot a row' > "$tmp/names"
    printf '%s\n' 'kept.c' > "$tmp/files"
    echo kept.c > "$tmp/list"
    scan "$tmp" "$tmp/list" "$tmp/names" "$tmp/files" > "$tmp/found"
    [ ! -s "$tmp/found" ] || { echo "RED: sample words plant: a listed slot word was taken for a stale name:"; cat "$tmp/found"; rm -rf "$tmp"; exit 1; }
    rm -rf "$tmp"
    echo "sample words plant: GREEN ($n stale lines found by their own search, 3 listed slot lines left alone)"
    exit 0
fi
check
