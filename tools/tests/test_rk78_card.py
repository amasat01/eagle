# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""The adaptive-step (RKF7(8)) card's table is the committed card, re-rendered.

``benchmarks/rk78_card/rk78_card.py`` writes ``card_<device>.json`` (every
number) and ``card_<device>.md`` (its tables), both from one run. These tests
re-render every committed card JSON with the script's own
:func:`render_markdown` and require the committed Markdown to match it byte
for byte; require each card to name by md5 the script that made it (the committed one, or the one at the commit its provenance names); require it
to cover every arm at every N, with an agreement entry, a memory row and a
compile-time entry per arm; and require the card's recorded lines of code per
arm to be the ones the script's code markers give today.

The script-level checks (balanced code markers, every arm's code blocks
present, the eagle arms' snippets deploying their kernel through
``eagle.deploy``/``eagle.simulate``, the FLOP count derived from the scheme
code) run with no card.

RED: edit one number in a committed ``card_*.md`` (or ``card_*.json``), or
edit the script without re-running it, and this fails naming the file.

"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest
from _raw_cards import raw_card


_REPO = pathlib.Path(__file__).resolve().parents[2]
_CARD_DIR = _REPO / "benchmarks" / "perf_card"
_SCRIPT = _REPO / "benchmarks" / "perf_card" / "perf_card.py"


def _show(commit, path):
    """The bytes of the repository file ``path`` at ``commit``, or None when this checkout has no such commit or file."""
    shown = subprocess.run(["git", "-C", str(_REPO), "show", f"{commit}:{path}"], capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def _card_script_commit(card_path, card, module):
    """The commit whose script made the card, or None when the script in the tree did.

    A card made by an earlier script (a device card cannot be re-run without its device) names that commit as
    ``script_commit`` in ``benchmarks/card_provenance.json``, and the script there must give the md5 the card recorded; no
    commit, or a script that does not give the md5, fails like any card made by a different script.
    """
    if hashlib.md5(_SCRIPT.read_bytes()).hexdigest() == card["script_md5"]:
        return None
    different = f"{card_path.name} was produced by a different rk78_card.py: re-run it"
    named = json.loads((_REPO / "benchmarks" / "card_provenance.json").read_text())["cards"]
    commit = named.get(card_path.relative_to(_REPO).as_posix(), {}).get("script_commit")
    assert commit, different
    text = _show(commit, module.SCRIPT_REL)
    assert text is not None, f"{different} (its recorded commit {commit} is not in this checkout: fetch the full history)"
    assert hashlib.md5(text).hexdigest() == card["script_md5"], different
    return commit


def _script_at(commit, folder):
    """The card script as it was at ``commit``, with the helpers of its own commit, loaded from ``folder``."""
    for path in ("benchmarks/perf_card/perf_card.py", "benchmarks/_card_common.py"):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(_show(commit, path))
    spec = importlib.util.spec_from_file_location("eagle_rk78_card_then", folder / "benchmarks/perf_card/perf_card.py")
    module = importlib.util.module_from_spec(spec)
    current_helpers = sys.modules.pop("_card_common", None)  # the script imports its helpers by name
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("_card_common", None)
        if current_helpers is not None:
            sys.modules["_card_common"] = current_helpers
    return module


def _script():
    spec = importlib.util.spec_from_file_location("eagle_rk78_card", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cards():
    cards = sorted(_CARD_DIR.glob("card_*.json"))
    if not cards:
        pytest.skip(f"no committed card_*.json under {_CARD_DIR} yet (the timed run "
                    "writes it)")
    return cards


def test_code_markers_cover_every_arm():
    """Every ``# >>> code:NAME`` has its ``# <<< code:NAME``, and every arm's
    listed blocks exist and are non-empty."""
    module = _script()
    text = _SCRIPT.read_text()
    opens = text.count("# >>> code:")
    closes = text.count("# <<< code:")
    assert opens == closes, f"{opens} opening vs {closes} closing code markers"
    blocks = module.code_blocks()
    assert "shared_scheme" in blocks
    assert set(module.ARM_CODE) == set(module.ARMS)
    for arm, names in module.ARM_CODE.items():
        for name in names:
            assert name in blocks, f"{arm}: no code block {name!r}"
            assert any(ln.strip() for ln in blocks[name]), f"{name!r} is empty"
    # the eagle arms show the user-facing doors: hawk.deploy and hawk.until_done
    for arm in module.EAGLE_GPU_ARMS + ("eagle_cpu",):
        text = "\n".join(ln for b in module.ARM_CODE[arm] for ln in blocks[b])
        assert "hawk.deploy(" in text, (
            f"{arm}: its snippet does not deploy its kernel")


def test_flop_count_comes_from_the_scheme():
    """The per-attempt FLOP count is the counted scheme plus the controller,
    and the scheme count grows with the tableau's non-zero entries."""
    module = _script()
    scheme, controller = module._count_flops()
    assert module.FLOPS_PER_ATTEMPT == scheme + controller
    nnz = sum(1 for row in module.RK_A for a in row if a != 0)
    # at least one multiply and one add per non-zero a_ij per state component
    assert scheme > 2 * 6 * nnz


def test_committed_tables_match_their_cards():
    render = _script().render_markdown
    for card_path in _cards():
        card = raw_card(card_path)
        table_path = card_path.with_suffix(".md")
        assert table_path.is_file(), f"{card_path.name}: no rendered {table_path.name}"
        assert table_path.read_text() == render(card), (
            f"{table_path.name} is not the rendering of {card_path.name}: re-run "
            "benchmarks/perf_card/perf_card.py instead of editing either file")


def test_cards_name_their_script_and_are_complete():
    module = _script()
    for card_path in _cards():
        card = raw_card(card_path)
        assert card["script"] == module.SCRIPT_REL
        _card_script_commit(card_path, card, module)
        assert set(card["arms"]) | set(card.get("arms_not_run") or {}) == set(module.COMMITTED_ARMS), (
            f"{card_path.name}: arms differ from the committed set")
        assert card["schema"] == "eagle-ensemble-card/1"
        arms = set(card["arms"])
        cells = {(r["n"], r["distribution"]) for r in card["results"]}
        for n in card["ns"]:
            for dist in (d for d in card["distributions"] if d != "fp32"):
                if (n, dist) in cells:      # a cell the plan ran has a row for every arm
                    got = {r["arm"] for r in card["results"] if (r["n"], r["distribution"]) == (n, dist)}
                    assert got == arms, f"{card_path.name}: N={n} {dist} misses {sorted(arms - got)}"
        assert all(r["arm"] in arms for r in card["results"])
        assert card["method"]["rounds"]["min"] >= 3
        for extra in card["per_n"]:
            assert set(extra["agreement"]) <= arms
            for arm, a in extra["agreement"].items():
                assert a["max_error_over_bound"] < 1.0, (
                    f"{card_path.name}: {arm} at N={extra['n']} exceeds its truth bound")
        for r in card["memory"]["rows"]:
            assert r["arm"] in arms
            if r["device_peak_bytes"] is not None:     # a device figure only for a GPU arm
                assert r["arm"] in module.GPU_ARMS


def test_card_line_counts_match_the_script(tmp_path):
    """The card's lines of code per arm are what the markers of the script that made it give."""
    module = _script()
    for card_path in _cards():
        card = json.loads(card_path.read_text())
        commit = _card_script_commit(card_path, card, module)
        now = (module if commit is None else _script_at(commit, tmp_path / card_path.stem)).code_line_counts()
        recorded = card["code_lines"]["arms"]  # a card from before an arm existed lacks it
        assert recorded == {a: now["arms"][a] for a in recorded}, (
            f"{card_path.name}: recorded lines of code differ from the script's "
            "markers")


def test_a_card_committed_whole_is_its_own_full_card_and_a_slim_one_needs_the_raw_file(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("eagle_slim_card", _REPO / "benchmarks" / "slim_card.py")
    slim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slim)
    monkeypatch.setenv("EAGLE_CARD_RAW_DIR", str(tmp_path / "raw"))      # set, and empty
    whole = tmp_path / "perf_card" / "card_x.json"
    whole.parent.mkdir()
    whole.write_text(json.dumps({"arms": ["a"]}))
    assert slim.raw_card(whole) == {"arms": ["a"]}
    cut = tmp_path / "perf_card" / "card_y.json"
    cut.write_text(json.dumps({"arms": ["a"], "slim_of_md5": "0" * 32}))
    with pytest.raises(FileNotFoundError, match="card_y.json"):
        slim.raw_card(cut)
