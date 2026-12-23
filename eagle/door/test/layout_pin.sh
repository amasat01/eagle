#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# The layout pin of the run door's two headers (eg_door.h and eg_unit_meta.h),
# each taken from the compiler's own parse of the header's OWN declarations
# (names eg_*, EG_*, written in that file and not in one it includes), never a
# hand copy and never a compiler's text dump. The header is parsed as C++23, so what sits
# under its C++ guard is seen too. The normalised form, one line each, sorted
# by byte value whatever the locale:
#
#   record <tag> size <bytes>
#   member <tag>.<name> type <spelling> offset <bytes> size <bytes>
#   typedef <name> type <spelling>
#   function <name> type <signature without parameter names>
#   constant <NAME> <value tokens, single-spaced>
#
# Names and spellings come from the compiler's structured (JSON) AST; offsets
# and sizes from offsetof and sizeof compiled (as C++23) for the target into an array
# whose values are read back from the assembly. The digest is the SHA-256 of
# that text, so any target with the same data model (LP64) gives one digest.
#
#   sh test/layout_pin.sh --check   the header compiles alone (a header marked
#                                   isolated: in a folder of its own, so it
#                                   includes nothing of eagle) as C11, C++17 and
#                                   C++23 with no implicit padding; the digest
#                                   is the one its pin file holds for its
#                                   major; the checked-in layout asserts equal
#                                   a fresh write
#   sh test/layout_pin.sh --write   write the layout asserts; record the digest
#                                   for a major that has no line yet (a major
#                                   that has one is never rewritten: a change
#                                   of the header moves the major)
#   sh test/layout_pin.sh --plant   plant each mutation in a copy of the header
#                                   and see the digest go red for it
#
# CLANG names the compiler (default: clang); PIN_TARGET adds target flags to
# every compile (e.g. "--target=x86_64-unknown-linux-gnu -ffreestanding"). Each header
# must also carry no history word (a replaced or "today" note) and name no front end.
# Needs python3 to read the JSON AST. Run from eagle/eagle/door.
set -u
# Every sort below is by byte value: a machine's collation order would otherwise
# reorder the lines and move the digest with the locale of whoever ran this.
LC_ALL=C
export LC_ALL

clang_cmd=${CLANG:-clang}
target=${PIN_TARGET:-}
here=$(cd "$(dirname "$0")" && pwd)
door=$(cd "$here/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

command -v "$clang_cmd" >/dev/null 2>&1 || { echo "RED: layout pin: no compiler '$clang_cmd' (set CLANG)"; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "RED: layout pin: no python3"; exit 2; }
if command -v sha256sum >/dev/null 2>&1; then digest_of() { sha256sum | cut -d' ' -f1; }
else digest_of() { shasum -a 256 | cut -d' ' -f1; }
fi

# The pinned headers: <header> <major macro> <pin file> <layout asserts>.
# The unit meta has its own major and pin: a change of it never touches the pin of the door.
pins() {
  echo "eg_door.h EG_DOOR_VERSION_MAJOR door_layout.pin door_layout.h shared"
  echo "eg_unit_meta.h EG_META_SCHEMA_MAJOR meta_layout.pin meta_layout.h isolated"
}

# Every EG_ macro written in header $1 itself, and its value tokens.
macros() {
  "$clang_cmd" $target -x c -std=c11 -dD -E "$1" 2>/dev/null |
    awk -v h="$(basename "$1")" '/^# [0-9]+ "/ { n = split($3, p, "/"); cur = p[n]; sub(/"$/, "", cur); next }
                                 /^#define EG_/ && cur == h { print }' | tr -s ' \t' ' ' | sort
}

# The declarations of header $1, then its numbers: writes $work/decls.txt (one
# record, member, typedef or function per line, numbers as @k placeholders)
# and $work/probe.c (offsetof and sizeof of each, in placeholder order).
declarations() {
  "$clang_cmd" $target -x c++ -std=c++23 -fsyntax-only -Xclang -ast-dump=json "$1" > "$work/ast.json" 2>/dev/null ||
    { echo "RED: $(basename "$1") does not parse as C++23"; return 1; }
  python3 - "$work/ast.json" "$work/decls.txt" "$work/probe.c" "$(basename "$1")" <<'PY'
import json, sys
ast = json.load(open(sys.argv[1]))
lines, numbers = [], []
header = sys.argv[4]
current = [""]
def track(part):
    # The AST names a file only where it changes: follow it in emission order.
    if isinstance(part, dict):
        if "file" in part:
            current[0] = part["file"].split("/")[-1]
        for key, value in part.items():
            if key != "includedFrom":
                track(value)
def own(name):
    return name.startswith("eg_") and current[0] == header
def walk(node):
    track(node.get("loc"))
    track(node.get("range"))
    kind, name = node.get("kind"), node.get("name", "")
    if kind in ("RecordDecl", "CXXRecordDecl") and own(name) and node.get("completeDefinition"):
        tag = node.get("tagUsed", "struct") + " " + name
        numbers.append("sizeof(%s)" % tag)
        lines.append("record %s size @%d" % (tag, len(numbers) - 1))
        for f in node.get("inner", []):
            if f.get("kind") != "FieldDecl":
                continue
            m = f["name"]
            numbers.append("offsetof(%s, %s)" % (tag, m))
            numbers.append("sizeof(((%s*)0)->%s)" % (tag, m))
            lines.append("member %s.%s type %s offset @%d size @%d"
                         % (tag, m, f["type"]["qualType"], len(numbers) - 2, len(numbers) - 1))
        return
    if kind == "TypedefDecl" and own(name):
        lines.append("typedef %s type %s" % (name, node["type"]["qualType"]))
    elif kind == "FunctionDecl" and own(name):
        lines.append("function %s type %s" % (name, node["type"]["qualType"]))
    for child in node.get("inner", []):
        walk(child)
walk(ast)
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
probe = "#include <stddef.h>\n#include \"%s\"\nextern const unsigned long long eg_pin_numbers[];\nconst unsigned long long eg_pin_numbers[] = {\n" % sys.argv[4]
probe += "".join("    %s,\n" % n for n in numbers) + "};\n"
open(sys.argv[3], "w").write(probe)
PY
}

# The normalised parse of header $1 (the form stated above).
parse() {
  declarations "$1" || return 1
  "$clang_cmd" $target -x c++ -std=c++23 -O0 -S -I "$(dirname "$1")" -o "$work/probe.s" "$work/probe.c" 2>/dev/null ||
    { echo "RED: the layout probe of $(basename "$1") does not compile"; return 1; }
  awk '$1 == ".quad" { print $2 }' "$work/probe.s" > "$work/numbers.txt"
  awk 'NR == FNR { n[FNR - 1] = $1; next }
       { for (i = 1; i <= NF; ++i) if ($i ~ /^@[0-9]+$/) $i = n[substr($i, 2) + 0]; print }' \
    "$work/numbers.txt" "$work/decls.txt" | sort
  macros "$1" | sed 's/^#define /constant /'
}

major_of() {
  macros "$1" | awk -v m="$2" '$2 == m { v = $3; sub(/[uU]$/, "", v); print v }'
}

# The layout asserts of header $1 (included as eagle/door/$2): a size assert per
# record, an offset and size assert per member, a value assert per integer
# constant, all from the normalised parse.
asserts() {
  guard=$(echo "$2" | tr 'a-z.' 'A-Z_' | sed 's/^/EG_PIN_/')
  echo "/* Generated by test/layout_pin.sh --write from the compiler's parse of"
  echo " * $2: do not edit. Each assert names what moved. */"
  echo "#ifndef $guard"
  echo "#define $guard"
  echo
  echo "#include <assert.h>    // static_assert, a keyword of C++ and a macro of C11"
  echo "#include <stddef.h>"
  echo
  echo "#include \"eagle/door/$2\""
  echo
  parse "$1" | awk '
    $1 == "record" { printf "static_assert(sizeof(%s %s) == %s, \"%s %s: size\");\n", $2, $3, $5, $2, $3 }
    $1 == "member" { split($3, at, "."); tag = $2 " " at[1]; m = at[2]
      off = $(NF - 2); size = $NF
      printf "static_assert(offsetof(%s, %s) == %s, \"%s.%s: offset\");\n", tag, m, off, tag, m
      printf "static_assert(sizeof(((%s*)0)->%s) == %s, \"%s.%s: size\");\n", tag, m, size, tag, m }
    $1 == "constant" && $2 ~ /^EG_[A-Z0-9_]+$/ && NF >= 3 {
      value = $3; for (i = 4; i <= NF; ++i) value = value " " $i
      if (value ~ /"/) next
      printf "static_assert((%s) == (%s), \"%s: value\");\n", $2, value, $2 }'
  echo
  echo "#endif"
}

# (a) the header compiles alone, with no implicit padding, in every language.
compiles_alone() {
  ok=0
  src=$1
  if [ "$2" = isolated ]; then
    rm -rf "$work/isolated"; mkdir -p "$work/isolated"
    cp "$1" "$work/isolated/"
    src="$work/isolated/$(basename "$1")"
  fi
  for std in c11 c++17 c++23; do
    case $std in c11) lang=c ;; *) lang=c++ ;; esac
    if ! "$clang_cmd" $target -x $lang -std=$std -fsyntax-only -Wall -Wextra -Wpadded -Werror -pedantic \
         -Xclang -fdump-record-layouts-complete "$src" > /dev/null 2> "$work/alone.txt"; then
      echo "RED: $(basename "$1") does not compile alone as $std with -Wpadded -Werror: $(grep -m1 -E 'error' "$work/alone.txt")"
      ok=1
    fi
  done
  return $ok
}

# (c) the header's text carries no history word and names no front end.
HISTORY_WORDS='replaces|today|hawk|front end'    # any case
words_in() {
  hits=$(grep -niE "$HISTORY_WORDS" "$1" | head -1)
  if [ -n "$hits" ]; then echo "RED: $(basename "$1") carries a history word or names a front end: $hits"; return 1; fi
}

# (b) the digest of header $1 is the pinned line of its major.
pinned() {
  name=$(basename "$1"); major=$(major_of "$1" "$2")
  sum=$(parse "$1" | digest_of)
  line=$(awk -v n="$name" -v m="$major" '$1 == n && $2 == m { print $3 }' "$here/$3")
  if [ -z "$line" ]; then echo "RED: $name major $major has no line in test/$3"; return 1; fi
  if [ "$line" != "$sum" ]; then
    echo "RED: $name changed within major $major (parse $sum, pinned $line): raise $2"
    return 1
  fi
}

check() {
  failed=0
  pins > "$work/pins"
  while read -r header macro pin asserted mode; do
    compiles_alone "$door/$header" "$mode" || failed=1
    words_in "$door/$header" || failed=1
    pinned "$door/$header" "$macro" "$pin" || failed=1
    asserts "$door/$header" "$header" > "$work/fresh.h"
    if ! cmp -s "$work/fresh.h" "$here/$asserted"; then
      echo "RED: test/$asserted is not the write of $header's parse: run sh test/layout_pin.sh --write"
      failed=1
    fi
  done < "$work/pins"
  [ $failed -eq 0 ] && echo "layout pin: GREEN ($(pins | wc -l | tr -d ' ') headers)"
  return $failed
}

write() {
  pins > "$work/pins"
  while read -r header macro pin asserted mode; do
    asserts "$door/$header" "$header" > "$here/$asserted"
    major=$(major_of "$door/$header" "$macro")
    sum=$(parse "$door/$header" | digest_of)
    touch "$here/$pin"
    have=$(awk -v n="$header" -v m="$major" '$1 == n && $2 == m { print $3 }' "$here/$pin")
    if [ -z "$have" ]; then echo "$header $major $sum" >> "$here/$pin"
    elif [ "$have" != "$sum" ]; then
      echo "RED: $header changed within major $major: raise $macro; the pin of a major is never rewritten"
      return 1
    fi
  done < "$work/pins"
}

# A mutation: the header it is planted in, its name, the text a changed line of
# the parse must hold (the mutation's own reason), and the perl program that
# plants it.
mutations() {
  cat <<'EOF'
eg_door.h|two members swapped|flags|if (/^struct eg_ctx_settings \{/ .. /^\};/) { s/^    uint32_t flags;/    uint32_t PLANT;/; s/^    uint32_t abi_major;/    uint32_t flags;/; s/^    uint32_t PLANT;/    uint32_t abi_major;/ }
eg_door.h|a member retyped|abi_major type uint64_t|if (/^struct eg_ctx_settings \{/ .. /^\};/) { s/^    uint32_t abi_major;/    uint64_t abi_major;/ }
eg_door.h|a member appended|planted|if (/^struct eg_ctx_settings \{/ .. /^\};/) { s/^\};/    int32_t planted;\n};/ }
eg_door.h|a member dropped|eg_ctx_settings.flags|if (/^struct eg_ctx_settings \{/ .. /^\};/) { s/^    uint32_t flags;.*$// }
eg_door.h|a constant changed|EG_BAD_REQUEST|s/^#define EG_BAD_REQUEST 2$/#define EG_BAD_REQUEST 9/
eg_door.h|a function added|eg_planted|s/^eg_status eg_error\(/eg_status eg_planted(eg_ctx* ctx);\neg_status eg_error(/
eg_door.h|a struct under the C++ guard|eg_cpp_planted|s/^extern "C" \{$/struct eg_cpp_planted { int planted; };\nextern "C" {/
eg_door.h|a function under the C++ guard|eg_cpp_function|s/^extern "C" \{$/extern "C" {\nint eg_cpp_function(void);/
eg_unit_meta.h|two members swapped in a fact|eg_unit_fact.kind type int32_t offset 0|if (/^struct eg_unit_fact \{/ .. /^\};/) { s/^    uint32_t struct_size;/    int32_t PLANT;/; s/^    int32_t kind;/    uint32_t struct_size;/; s/^    int32_t PLANT;/    int32_t kind;/ }
eg_unit_meta.h|a fact's number retyped|eg_unit_fact.number type int32_t|if (/^struct eg_unit_fact \{/ .. /^\};/) { s/^    int64_t number;/    int32_t number;/ }
eg_unit_meta.h|a member appended to a fact|eg_unit_fact.planted|if (/^struct eg_unit_fact \{/ .. /^\};/) { s/^\};/    int32_t planted;\n};/ }
eg_unit_meta.h|a member dropped from a fact|eg_unit_fact.number|if (/^struct eg_unit_fact \{/ .. /^\};/) { s/^    int64_t number;.*$// }
eg_unit_meta.h|an image format changed|EG_FACT_IMAGE_FORMAT_CUBIN|s/^#define EG_FACT_IMAGE_FORMAT_CUBIN 2$/#define EG_FACT_IMAGE_FORMAT_CUBIN 9/
eg_unit_meta.h|a target key changed|EG_TARGET_KEY_CUDA|s/^#define EG_TARGET_KEY_CUDA "cuda"$/#define EG_TARGET_KEY_CUDA "gpu"/
eg_unit_meta.h|a fact name changed|EG_FACT_PTX_ISA|s/^#define EG_FACT_PTX_ISA "ptx_isa"$/#define EG_FACT_PTX_ISA "isa"/
eg_unit_meta.h|an include of the run door|does not compile alone|s/^#include <stdint.h>$/#include <stdint.h>\n#include "eg_door.h"/
eg_door.h|a history word|carries a history word|s/^#ifndef EG_DOOR_H$/\/* Calls today: a note *\/\n#ifndef EG_DOOR_H/
eg_door.h|a capitalised history word|carries a history word|s/^#ifndef EG_DOOR_H$/\/* Replaces the old call *\/\n#ifndef EG_DOOR_H/
eg_unit_meta.h|a capitalised front end|carries a history word|s/^#ifndef EG_UNIT_META_H$/\/* Hawk reads this *\/\n#ifndef EG_UNIT_META_H/
eg_unit_meta.h|a front end named|carries a history word|s/^#ifndef EG_UNIT_META_H$/\/* written by the front end *\/\n#ifndef EG_UNIT_META_H/
EOF
}

plant() {
  failed=0
  pins > "$work/pins"
  mutations > "$work/mutations"
  mkdir -p "$work/plant"
  while IFS='|' read -r header what reason program; do
    cp "$door"/eg_door.h "$door"/eg_unit_meta.h "$work/plant/"    # a planted header sits beside the unplanted ones it includes
    perl -pe "$program" "$door/$header" > "$work/plant/$header"
    if cmp -s "$work/plant/$header" "$door/$header"; then
      echo "RED: plant '$what': the mutation did not apply to $header"; failed=1; continue
    fi
    mode=$(awk -v h="$header" '$1 == h { print $5 }' "$work/pins")
    case $reason in
      "does not compile alone") own=$(compiles_alone "$work/plant/$header" "$mode" 2>&1 | grep -m1 -F "$reason") ;;
      "carries a history word") own=$(words_in "$work/plant/$header" 2>&1 | grep -m1 -F "$reason") ;;
      *) own=- ;;
    esac
    if [ "$own" != "-" ]; then    # judged by the include-alone or the words check, not by the digest
      if [ -n "$own" ]; then echo "planted $what ($header): $(echo "$own" | cut -c1-120)"
      else echo "RED: plant '$what': $header passes the check it should fail"; failed=1
      fi
      continue
    fi
    parse "$door/$header" > "$work/base.parse" || { echo "RED: plant '$what': $(cat "$work/base.parse")"; failed=1; continue; }
    parse "$work/plant/$header" > "$work/plant.parse" || { echo "RED: plant '$what': $(cat "$work/plant.parse")"; failed=1; continue; }
    if [ "$(digest_of < "$work/plant.parse")" = "$(digest_of < "$work/base.parse")" ]; then
      echo "RED: plant '$what': the digest did not change"; failed=1; continue
    fi
    own=$(diff "$work/base.parse" "$work/plant.parse" | grep '^[<>]' | grep -m1 -F "$reason")
    if [ -n "$own" ]; then echo "planted $what ($header): red at: $own"
    else echo "RED: plant '$what': no changed line holds '$reason'"; failed=1
    fi
  done < "$work/mutations"
  [ $failed -eq 0 ] && echo "layout pin plant: GREEN ($(mutations | wc -l | tr -d ' ') mutations, each red for its own reason)"
  return $failed
}

case ${1:-} in
  --check) check ;;
  --write) write ;;
  --plant) plant ;;
  *) echo "usage: sh test/layout_pin.sh --check | --write | --plant"; exit 2 ;;
esac
