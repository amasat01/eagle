#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Convert the Doxygen XML of the docs build into ``reference.jsonl``, one JSON object per line.

The keys of a record are, in this order: ``name`` (qualified), ``kind``, ``sig`` (the declaration), ``summary`` (the
brief text), ``text`` (brief and detailed text), ``file`` (relative to the repository root) and ``line``. Records are
sorted by name, file and line, so a second run writes the same bytes.

The record set is every public member and compound whose location is a header under the Doxyfile's INPUT (the XML
holds nothing else), outside a ``detail`` namespace or folder and outside the vendored files named by ``--vendored``.
Macros, enumerators and files are not records. A record with an empty text stops the run with exit status 1 and
names its file and line, so the file is never written with a member that says nothing.

    python3 ref_index.py <doxygen xml folder> <output file> [--root <repository root>] [--vendored <header>]...

``--vendored`` names a header copied from another project, by its path under the root; the path must exist there, and
its members are not ours to describe. A header of that kind sits at a different place in each repository, so the
caller says where.
"""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

HEADER_SUFFIXES = (".h", ".hpp", ".cuh")
# Compounds that are records; a namespace is not (its members are, and its text is the members' business).
COMPOUND_KINDS = ("class", "struct", "union", "concept")
MEMBER_HOLDERS = COMPOUND_KINDS + ("namespace",)

# Markers for paragraph and code-line ends while flattening; source newlines collapse to spaces.
_PARAGRAPH = "\x01"
_CODE_LINE = "\x02"


def _flatten(element):
    """Return the text of an XML element with paragraph and code-line ends marked."""
    parts = [element.text or ""]
    for child in element:
        if child.tag == "sp":
            parts.append(" ")
        elif child.tag in ("ndash", "mdash"):
            parts.append("-")
        else:
            parts.append(_flatten(child))
        parts.append(child.tail or "")
    if element.tag in ("para", "title"):
        parts.append(_PARAGRAPH)
    elif element.tag == "codeline":
        parts.append(_CODE_LINE)
    return "".join(parts)


def description_text(element):
    """Return the plain text of a ``briefdescription`` or ``detaileddescription`` element (empty when absent)."""
    if element is None:
        return ""
    raw = re.sub(r"[ \t]*\n\s*", " ", _flatten(element))
    raw = raw.replace(_PARAGRAPH, "\n\n").replace(_CODE_LINE, "\n")
    lines = [line.rstrip() for line in raw.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _norm(text):
    return " ".join((text or "").split())


def _template_prefix(definition):
    params = definition.find("templateparamlist")
    if params is None:
        return ""
    items = []
    for param in params.findall("param"):
        declared = (
            _norm("".join(param.find("type").itertext()))
            if param.find("type") is not None
            else ""
        )
        name = (
            _norm("".join(param.find("declname").itertext()))
            if param.find("declname") is not None
            else ""
        )
        items.append(_norm(declared + " " + name))
    return "template <" + ", ".join(items) + "> "


def _is_detail(qualified_name, path):
    scopes = qualified_name.split("::") + path.split("/")
    return any(scope == "detail" or scope.endswith("_detail") for scope in scopes)


def relative_path(path, root):
    """Return ``path`` relative to the repository ``root``; a path outside the root is an error."""
    if not os.path.isabs(path):
        return path
    rel = os.path.relpath(path, root)
    if rel.startswith(".."):
        raise ValueError("%s is outside the repository root %s" % (path, root))
    return rel.replace(os.sep, "/")


def _is_declaration_only(compound):
    """True for a forward declaration (a primary template whose specialisations carry the texts)."""
    location = compound.find("location")
    return location is not None and location.get("bodyend") == "-1"


def _record(element, name, kind, sig, root, vendored):
    """Build a record from a compound or member element, or None when it is not in a public header."""
    location = element.find("location")
    if location is None:
        return None
    path = location.get("file", "")
    if not path.endswith(HEADER_SUFFIXES):
        return None
    path = relative_path(path, root)
    if _is_detail(name, path) or path in vendored:
        return None
    brief = description_text(element.find("briefdescription"))
    detail = description_text(element.find("detaileddescription"))
    text = "\n\n".join(part for part in (brief, detail) if part)
    summary = brief or text.split("\n\n")[0]
    return {
        "name": name,
        "kind": kind,
        "sig": sig,
        "summary": summary,
        "text": text,
        "file": path,
        "line": int(location.get("line", "0")),
    }


def _member_records(compound, compound_name, root, vendored, seen):
    for member in compound.iter("memberdef"):
        if member.get("prot") != "public" or member.get("id") in seen:
            continue
        seen.add(member.get("id"))
        short = member.findtext("name", "")
        if short.startswith("@"):
            continue
        name = member.findtext("qualifiedname") or compound_name + "::" + short
        sig = _norm(
            _template_prefix(member)
            + _declarator(
                member.findtext("definition", ""), member.findtext("argsstring", "")
            )
        )
        record = _record(member, name, member.get("kind"), sig, root, vendored)
        if record is not None:
            yield record


def _declarator(definition, args):
    """Return the definition with its argument list; an array extent is already part of the definition."""
    if args and _norm(definition).endswith(_norm(args)):
        return definition
    return definition + args


def _count_macros(file_compound, root, vendored):
    """Count the ``#define`` macros of a header that would otherwise be records (they are left out)."""
    total = 0
    for member in file_compound.iter("memberdef"):
        location = member.find("location")
        if member.get("kind") != "define" or location is None:
            continue
        path = location.get("file", "")
        if path.endswith(HEADER_SUFFIXES):
            path = relative_path(path, root)
            total += not (_is_detail("", path) or path in vendored)
    return total


def read_records(xml_folder, root, vendored=()):
    """Return (records, counts): every record of the Doxygen XML in ``xml_folder`` and what was left out.

    ``vendored`` lists headers (paths under ``root``) whose members are left out; each must be a file.
    """
    for path in vendored:
        if not os.path.isfile(os.path.join(root, path)):
            raise ValueError(
                "%s is not a file under the repository root %s" % (path, root)
            )
    records = []
    counts = {"macros": 0}
    seen = set()
    for file_name in sorted(os.listdir(xml_folder)):
        if not file_name.endswith(".xml"):
            continue
        tree = ET.parse(os.path.join(xml_folder, file_name)).getroot()
        for compound in tree.findall("compounddef"):
            kind = compound.get("kind")
            name = compound.findtext("compoundname", "")
            if kind == "file":
                counts["macros"] += _count_macros(compound, root, vendored)
                continue
            if (
                kind not in MEMBER_HOLDERS
                or compound.get("prot", "public") != "public"
                or "@" in name
            ):
                continue
            if (
                kind in COMPOUND_KINDS
                and not _is_declaration_only(compound)
                and compound.get("id") not in seen
            ):
                seen.add(compound.get("id"))
                sig = _norm(_template_prefix(compound) + kind + " " + name)
                record = _record(compound, name, kind, sig, root, vendored)
                if record is not None:
                    records.append(record)
            records.extend(_member_records(compound, name, root, vendored, seen))
    records.sort(key=lambda record: (record["name"], record["file"], record["line"]))
    return records, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("xml_folder", help="the Doxygen XML output folder")
    parser.add_argument("output", help="the reference.jsonl file to write")
    parser.add_argument(
        "--root",
        default=".",
        help="repository root that absolute paths are made relative to",
    )
    parser.add_argument(
        "--vendored",
        action="append",
        default=[],
        help="a header copied from another project, relative to the root (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        records, counts = read_records(
            args.xml_folder, os.path.abspath(args.root), tuple(args.vendored)
        )
    except ValueError as error:
        print("ref_index: %s" % error, file=sys.stderr)
        return 1
    empty = [record for record in records if not record["text"]]
    for record in empty:
        print(
            "%s:%d: %s has no text" % (record["file"], record["line"], record["name"]),
            file=sys.stderr,
        )
    if empty:
        print(
            "ref_index: %d record(s) without a text; nothing written" % len(empty),
            file=sys.stderr,
        )
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    by_kind = {}
    for record in records:
        by_kind[record["kind"]] = by_kind.get(record["kind"], 0) + 1
    summary = ", ".join("%s %d" % (kind, by_kind[kind]) for kind in sorted(by_kind))
    print(
        "ref_index: %d records (%s); %d macros left out"
        % (len(records), summary, counts["macros"])
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
