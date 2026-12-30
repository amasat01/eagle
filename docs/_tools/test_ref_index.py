# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests of ref_index.py on a small Doxygen XML folder that each test writes itself."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import ref_index

COMPOUND = """<?xml version='1.0' encoding='UTF-8' standalone='no'?>
<doxygen>
  <compounddef id="{ident}" kind="{kind}" prot="public">
    <compoundname>{name}</compoundname>
    <briefdescription>{brief}</briefdescription>
    <detaileddescription>{detail}</detaileddescription>
    <location file="{path}" line="{line}" bodystart="{line}" bodyend="{body_end}"/>
    <sectiondef kind="public-func">{members}</sectiondef>
  </compounddef>
</doxygen>
"""

MEMBER = """<memberdef kind="{kind}" id="{ident}" prot="{prot}">
  <type>{type}</type>
  <definition>{definition}</definition>
  <argsstring>{args}</argsstring>
  <name>{name}</name>
  <qualifiedname>{qualified}</qualifiedname>
  {params}
  <briefdescription>{brief}</briefdescription>
  <detaileddescription></detaileddescription>
  <location file="{path}" line="{line}" bodystart="{line}" bodyend="-1"/>
</memberdef>"""


def para(text):
    return "<para>%s</para>" % text if text else ""


def member(name, kind="function", **fields):
    values = {
        "kind": kind,
        "ident": "m_" + name,
        "prot": "public",
        "type": "int",
        "definition": "int lib::Widget::" + name,
        "args": "",
        "name": name,
        "qualified": "lib::Widget::" + name,
        "params": "",
        "brief": para("Says what " + name + " is."),
        "path": "lib/Widget.h",
        "line": 10,
    }
    values.update(fields)
    return MEMBER.format(**values)


def compound(name="lib::Widget", kind="struct", members=(), **fields):
    values = {
        "ident": "c_" + name.replace("::", "_"),
        "kind": kind,
        "name": name,
        "brief": para("A widget."),
        "detail": para("It holds a value."),
        "path": "lib/Widget.h",
        "line": 5,
        "body_end": 40,
        "members": "".join(members),
    }
    values.update(fields)
    return COMPOUND.format(**values)


class RefIndexTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.xml = os.path.join(self.folder, "xml")
        os.mkdir(self.xml)
        self.output = os.path.join(self.folder, "html", "reference.jsonl")

    def write_xml(self, name, text):
        with open(os.path.join(self.xml, name), "w", encoding="utf-8") as out:
            out.write(text)

    def make_file(self, relative):
        path = os.path.join(self.folder, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            out.write("// copied header\n")

    def run_tool(self, root=None, vendored=()):
        errors = io.StringIO()
        argv = [self.xml, self.output, "--root", root or self.folder]
        for path in vendored:
            argv += ["--vendored", path]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(errors),
        ):
            status = ref_index.main(argv)
        return status, errors.getvalue()

    def records(self):
        with open(self.output, encoding="utf-8") as lines:
            return [json.loads(line) for line in lines]

    def test_class_function_field_and_typedef_become_records(self):
        args = "<param><type>int</type><declname>a</declname></param>"
        self.write_xml(
            "struct_widget.xml",
            compound(
                members=(
                    member("scale", args="(int a) const", params=args),
                    member(
                        "value", kind="variable", definition="int lib::Widget::value"
                    ),
                    member(
                        "Index",
                        kind="typedef",
                        definition="using lib::Widget::Index = int",
                    ),
                )
            ),
        )
        self.assertEqual(self.run_tool(), (0, ""))
        found = {record["name"]: record for record in self.records()}
        self.assertEqual(
            sorted(found),
            [
                "lib::Widget",
                "lib::Widget::Index",
                "lib::Widget::scale",
                "lib::Widget::value",
            ],
        )
        self.assertEqual(found["lib::Widget"]["kind"], "struct")
        self.assertEqual(found["lib::Widget"]["sig"], "struct lib::Widget")
        self.assertEqual(found["lib::Widget"]["text"], "A widget.\n\nIt holds a value.")
        self.assertEqual(
            found["lib::Widget::scale"]["sig"], "int lib::Widget::scale(int a) const"
        )
        self.assertEqual(found["lib::Widget::scale"]["summary"], "Says what scale is.")
        self.assertEqual(found["lib::Widget::value"]["kind"], "variable")
        self.assertEqual(found["lib::Widget::Index"]["kind"], "typedef")
        self.assertEqual(
            list(found["lib::Widget"]),
            ["name", "kind", "sig", "summary", "text", "file", "line"],
        )

    def test_member_of_a_detail_namespace_is_left_out(self):
        self.write_xml(
            "struct_inner.xml",
            compound(
                name="lib::detail::Inner",
                members=(member("hidden", qualified="lib::detail::Inner::hidden"),),
            ),
        )
        self.write_xml("struct_widget.xml", compound(members=(member("shown"),)))
        self.assertEqual(self.run_tool()[0], 0)
        self.assertEqual(
            [record["name"] for record in self.records()],
            ["lib::Widget", "lib::Widget::shown"],
        )

    def test_member_in_a_detail_folder_is_left_out(self):
        self.write_xml(
            "struct_widget.xml",
            compound(members=(member("deep", path="lib/detail/Deep.h"),)),
        )
        self.assertEqual(self.run_tool()[0], 0)
        self.assertEqual([record["name"] for record in self.records()], ["lib::Widget"])

    def test_vendored_private_and_forward_declared_names_are_left_out(self):
        self.write_xml(
            "struct_widget.xml",
            compound(
                members=(
                    member("secret", prot="private"),
                    member("copied", path="lib/third_party/copied.h"),
                )
            ),
        )
        self.write_xml("struct_fwd.xml", compound(name="lib::Fwd", body_end=-1))
        self.make_file("lib/third_party/copied.h")
        self.assertEqual(self.run_tool(vendored=["lib/third_party/copied.h"])[0], 0)
        self.assertEqual([record["name"] for record in self.records()], ["lib::Widget"])

    def test_vendored_header_is_left_out_by_its_real_path(self):
        self.write_xml(
            "struct_widget.xml",
            compound(members=(member("kept"), member("copied", path="x/dlpack.h"))),
        )
        self.make_file("x/dlpack.h")
        self.assertEqual(self.run_tool(vendored=["x/dlpack.h"])[0], 0)
        self.assertEqual(
            [record["name"] for record in self.records()],
            ["lib::Widget", "lib::Widget::kept"],
        )

    def test_vendored_path_that_does_not_exist_is_an_error(self):
        self.write_xml("struct_widget.xml", compound())
        status, errors = self.run_tool(vendored=["plugin/dlpack.h"])
        self.assertEqual(status, 1)
        self.assertIn("plugin/dlpack.h is not a file under the repository root", errors)
        self.assertFalse(os.path.exists(self.output))

    def test_en_and_em_dashes_become_hyphens(self):
        brief = para("Device-side view <ndash/> what a kernel takes<mdash/>or not.")
        self.write_xml("struct_widget.xml", compound(brief=brief))
        self.assertEqual(self.run_tool()[0], 0)
        self.assertEqual(
            self.records()[0]["summary"],
            "Device-side view - what a kernel takes-or not.",
        )

    def test_array_member_extent_appears_once_in_the_signature(self):
        self.write_xml(
            "struct_widget.xml",
            compound(
                members=(
                    member(
                        "lanes",
                        kind="variable",
                        definition="float lib::Widget::lanes[4]",
                        args="[4]",
                    ),
                )
            ),
        )
        self.assertEqual(self.run_tool()[0], 0)
        found = {record["name"]: record for record in self.records()}
        self.assertEqual(
            found["lib::Widget::lanes"]["sig"], "float lib::Widget::lanes[4]"
        )

    def test_empty_text_exits_one_and_names_the_record(self):
        self.write_xml(
            "struct_widget.xml", compound(members=(member("mute", brief="", line=77),))
        )
        status, errors = self.run_tool()
        self.assertEqual(status, 1)
        self.assertIn("lib/Widget.h:77: lib::Widget::mute has no text", errors)
        self.assertFalse(os.path.exists(self.output))

    def test_absolute_path_is_made_relative_to_the_root(self):
        absolute = os.path.join(self.folder, "lib", "Widget.h")
        self.write_xml(
            "struct_widget.xml",
            compound(path=absolute, members=(member("scale", path=absolute),)),
        )
        self.assertEqual(self.run_tool()[0], 0)
        self.assertEqual(
            {record["file"] for record in self.records()}, {"lib/Widget.h"}
        )

    def test_absolute_path_outside_the_root_is_refused(self):
        self.write_xml("struct_widget.xml", compound(path="/elsewhere/Widget.h"))
        status, errors = self.run_tool()
        self.assertEqual(status, 1)
        self.assertIn("/elsewhere/Widget.h is outside the repository root", errors)

    def test_second_run_writes_the_same_bytes(self):
        self.write_xml(
            "struct_a.xml",
            compound(name="lib::B", members=(member("f", qualified="lib::B::f"),)),
        )
        self.write_xml(
            "struct_b.xml",
            compound(name="lib::A", members=(member("g", qualified="lib::A::g"),)),
        )
        self.assertEqual(self.run_tool()[0], 0)
        with open(self.output, "rb") as first:
            first_bytes = first.read()
        self.assertEqual(self.run_tool()[0], 0)
        with open(self.output, "rb") as second:
            self.assertEqual(second.read(), first_bytes)
        self.assertEqual(
            [record["name"] for record in self.records()][:2], ["lib::A", "lib::A::g"]
        )


if __name__ == "__main__":
    unittest.main()
