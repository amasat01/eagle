#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Write the C++ API reference page from the headers of this tree.

The page has one section per namespace that the public headers under ``eagle/`` declare (``detail``
folders and the C door are left out: the door has its own page). A namespace the script has no summary
for, or a summary for a namespace that is gone, is an error, so the page cannot drift from the tree.
A few namespaces list their symbols by name, because the Sphinx C++ domain cannot render the
constrained overloads of the rest; every such name must still be declared in the headers.

    python3 docs/_tools/gen_cpp_api.py            write the page
    python3 docs/_tools/gen_cpp_api.py --check    exit 1 when the committed page differs from what would be written
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "content" / "concepts-and-reference" / "cpp-api-reference.rst"

# One line per namespace, in the reader's terms. The order is the order of the page.
SUMMARY = {
    "cuda": "Graph capture and launch (Stream, StreamCapturer, Graph, Launcher, Event), the GPU scan and reduction.",
    "cpu": "The host side: the OpenMP and SIMD dispatcher, the host graph, the host scan and reduction.",
    "exec": "How host stages run: the thread budget, the two schedules, partitions and tiles.",
    "graph": "Describe, lay out and print a graph; derive dependencies from the memory each node touches.",
    "conditional": "Skippable regions of a graph.",
    "compose": "Dual-mode composition of independently built launchable pieces.",
    "filtering": "Compaction, reordering and scans over flags.",
    "reduce": "Reduction nodes and the canonical fixed-order reduction tree.",
    "diff": "Reversing a stepped run: the forward records, the window driver, the transpose of a static graph.",
    "events": "Locating each sample's event inside its stop step, and the sensitivity of that stop.",
    "policy": "Pure rules for how launches are grouped and sized (fused or split dispatch, residency).",
    "launch": "Compile-time launch-bounds model of a kernel.",
    "array": "A runtime-typed strided array view and its element kinds.",
    "util": "Errors, logging, observers, slices, the busy guard.",
}

# Namespaces whose symbols are listed by name: (directive, qualified name, options).
NAMED = {
    "cpu": [
        (
            "doxygenstruct",
            "eagle::cpu::Host",
            ":members: launch, launchIf, launchIfNot, packetLaunch, packetLaunchIfNot, dispatchMasked, applyTail",
        ),
        ("doxygenclass", "eagle::cpu::Graph", ":members:"),
        ("doxygenstruct", "eagle::cpu::Reduction", ":members:"),
        ("doxygenstruct", "eagle::cpu::Scan", ":members:"),
    ],
    "exec": [
        ("doxygenenum", "eagle::exec::Schedule", ""),
        ("doxygenvariable", "eagle::exec::BRANCH_TASKS_MAX_SAMPLES", ""),
        ("doxygenfunction", "eagle::exec::host_max_threads", ""),
        ("doxygenfunction", "eagle::exec::host_threads_setting", ""),
        ("doxygenfunction", "eagle::exec::resolve", ""),
        ("doxygenstruct", "eagle::exec::HostBranchNode", ":members:"),
        ("doxygenfunction", "eagle::exec::runHostBranches", ""),
    ],
}

SKIPPED_PARTS = {"detail", "door"}
# Documented in the shared-types section, not as a namespace of its own.
COVERED_ELSEWHERE = {"err"}


def header_files() -> list[pathlib.Path]:
    found = []
    for path in sorted((ROOT / "eagle").rglob("*")):
        relative = path.relative_to(ROOT / "eagle")
        if path.suffix in (".h", ".cuh") and not SKIPPED_PARTS & set(relative.parts):
            found.append(path)
    return found


def declared_namespaces(files: list[pathlib.Path]) -> set[str]:
    names = set()
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(
            r"^namespace eagle\s*\{\s*\n\s*namespace (\w+)\s*\{", text, re.M
        ):
            names.add(match.group(1))
        for match in re.finditer(r"^namespace eagle::(\w+)", text, re.M):
            names.add(match.group(1))
    return names - COVERED_ELSEWHERE


def is_declared(qualified: str, files: list[pathlib.Path]) -> bool:
    last = qualified.rsplit("::", 1)[-1]
    pattern = re.compile(
        rf"\b(struct|class|enum|enum class|using)\s+{last}\b|\b{last}\s*(\(|=|\{{)"
    )
    return any(pattern.search(path.read_text(encoding="utf-8")) for path in files)


def section(namespace: str) -> str:
    title = f"``eagle::{namespace}``"
    lines = [title, "-" * len(title), "", SUMMARY[namespace], ""]
    if namespace in NAMED:
        for directive, name, option in NAMED[namespace]:
            lines += [f".. {directive}:: {name}", "   :project: EAGLE"]
            if option:
                lines.append(f"   {option}")
            lines.append("")
    else:
        lines += [
            f".. doxygennamespace:: eagle::{namespace}",
            "   :project: EAGLE",
            "   :members:",
            "",
        ]
    return "\n".join(lines)


def build() -> str:
    files = header_files()
    namespaces = declared_namespaces(files)
    unknown = sorted(namespaces - SUMMARY.keys())
    gone = sorted(SUMMARY.keys() - namespaces)
    if unknown or gone:
        sys.exit(
            f"gen_cpp_api: no summary for {unknown}; summary of a namespace the headers no longer declare: {gone}"
        )
    for names in NAMED.values():
        for _, name, _ in names:
            if not is_declared(name, files):
                sys.exit(f"gen_cpp_api: {name} is not declared in the headers")
    head = [
        "C++ API reference",
        "=================",
        "",
        ".. This page is written by docs/_tools/gen_cpp_api.py; edit the script, not the page.",
        "",
        "Every public class and function of the header-only C++ core, rendered from the doxygen comments.",
        "Include ``<eagle/eagle.h>`` for all of it, or the header of one folder, such as ``<eagle/graph.h>``.",
        "How the pieces fit together is on :doc:`graphs-host-dispatch-threads`.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 20 80",
        "",
        "   * - Namespace",
        "     - Holds",
    ]
    for namespace in SUMMARY:
        head += [f"   * - ``eagle::{namespace}``", f"     - {SUMMARY[namespace]}"]
    head += [
        "",
        "Shared types and error codes",
        "----------------------------",
        "",
        ".. doxygenfile:: typedefs.h",
        "   :project: EAGLE",
        "",
        ".. doxygenenum:: eagle::err::EagleErrorTypes",
        "   :project: EAGLE",
        "",
    ]
    body = [section(namespace) for namespace in SUMMARY]
    return "\n".join(head) + "\n" + "\n".join(body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail when the committed page is stale"
    )
    args = parser.parse_args()
    text = build()
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
            print(
                f"gen_cpp_api: {PAGE.relative_to(ROOT)} is stale; run docs/_tools/gen_cpp_api.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"gen_cpp_api: {PAGE.relative_to(ROOT)} is current ({len(SUMMARY)} namespaces)"
        )
        return 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"gen_cpp_api: wrote {PAGE.relative_to(ROOT)} ({len(SUMMARY)} namespaces)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
