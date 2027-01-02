#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Every function device/Seam.h declares is defined by an object of the device group (or its absent counterpart), so a library
# built without a device group loads the same as one with it.
#   sh test/seam_defined.sh <Seam.h> <object>
# FAIL names each declared function the object does not define; PASS counts them.
set -u
header=$1
object=$2
declared=$(grep -oE '\b(device_[a-z0-9_]+|pinned_alloc|pinned_free)\(' "$header" | tr -d '(' | sort -u)
# A Mach-O object prefixes every symbol with one more underscore; an ELF object does not, and its mangled names start `_Z`.
defined=$(nm -g "$object" | awk '$2 ~ /^[TtWw]$/ {print $3}' | sed 's/^__Z/_Z/' | c++filt | sed -n 's/^eagle::door::\([a-z0-9_]*\)(.*/\1/p')
missing=""
count=0
for name in $declared; do
  count=$((count + 1))
  echo "$defined" | grep -qx "$name" || missing="$missing $name"
done
if [ -n "$missing" ]; then
  echo "FAIL  $object does not define seam functions:$missing"
  exit 1
fi
echo "PASS  $object defines all $count functions device/Seam.h declares"
