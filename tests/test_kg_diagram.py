"""Tests for the UTF-8 knowledge-graph renderer and its two entry points.

The renderer lives in ``agent_core.kg_diagram`` and is shared by

* ``kg diagram`` — the REPL command (``agent_core.commands.kg_cmd``), which
  renders the in-memory graph;
* ``scripts/kg_diagram.py`` — the CLI, which renders a graph read from
  ``agent_memory.json``.

These tests pin the contract that matters for both: section order, the
``{value, ts}`` entry shape, compact vs nested layout, single-section
rendering, and the empty-graph message.  The CLI is exercised through its real
``main()`` on a temporary memory file, so the shim cannot drift from the
renderer it delegates to.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from agent_core.kg_diagram import (
    _entry_value,
    _section_order,
    load_graph,
    render,
    render_section,
)

ROOT = Path(__file__).resolve().parent.parent

GRAPH = {
    "symbols": {"run": {"value": "def run()", "ts": "2026-01-01T00:00:00"}},
    "facts": {"one": {"value": "first fact", "ts": "2026-01-02T00:00:00"}},
    "custom": {"x": {"value": "extra section", "ts": ""}},
    # a legacy / hand-edited entry: bare value, no {"value", "ts"} wrapper
    "tags": {"bare": "plain text tag"},
    # a corrupt section (not a mapping) must be skipped, not crash the render
    "broken": "not a dict",
}


def _load_script():
    """Import scripts/kg_diagram.py (the CLI) under a private module name."""
    spec = importlib.util.spec_from_file_location(
        "kg_diagram_cli", ROOT / "scripts" / "kg_diagram.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kg_diagram_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


cli = _load_script()


def test_section_order_is_canonical_then_extra() -> None:
    """Canonical sections come first, unknown ones after; bad shapes dropped."""
    assert _section_order(GRAPH) == ["facts", "tags", "symbols", "custom"]


def test_empty_graph_message() -> None:
    assert "empty" in render({})


def test_nested_layout_has_key_value_and_timestamp() -> None:
    out = render(GRAPH, width=60, source="mem.json")
    assert "source: mem.json" in out
    assert "\u25ba facts  (1)" in out
    assert "first fact" in out
    assert "2026-01-02T00:00:00" in out
    # the last entry of the last section must close with an elbow
    assert out.rstrip().splitlines()[-1].startswith("    ")


def test_compact_layout_puts_key_and_value_on_one_line() -> None:
    out = render(GRAPH, width=100, compact=True, clip=40)
    line = next(row for row in out.splitlines() if "one" in row)
    assert "one \u2014 first fact" in line
    assert "2026-01-02T00:00:00" in line


def test_clip_truncates_and_wraps_long_values() -> None:
    graph = {"facts": {"long": {"value": "word " * 60, "ts": ""}}}
    clipped = render(graph, width=40, clip=30)
    assert "\u2026" in clipped
    assert max(len(row) for row in clipped.splitlines()) < 60


def test_section_order_is_stable_and_deterministic() -> None:
    """Two renders of one graph must be byte-identical (pasteable evidence)."""
    assert render(GRAPH, width=72) == render(GRAPH, width=72)


def test_render_section_shows_only_that_section() -> None:
    out = render_section(GRAPH, "facts")
    assert out.startswith("\u25ba facts  (1)")
    assert "first fact" in out
    assert "plain text tag" not in out, "another section must not leak in"


def test_render_section_reports_missing_section() -> None:
    assert "no section 'nope'" in render_section(GRAPH, "nope")


def test_load_graph_reads_persisted_file(tmp_path: Path) -> None:
    mem = tmp_path / "agent_memory.json"
    mem.write_text(
        json.dumps({"knowledge_graph": GRAPH, "history": []}), encoding="utf-8"
    )
    assert set(load_graph(mem)) == set(GRAPH)


def test_load_graph_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_graph(tmp_path / "nope.json") == {}


def test_entry_value_accepts_legacy_bare_values() -> None:
    assert _entry_value("plain") == ("plain", "")
    assert _entry_value({"value": {"a": 1}, "ts": "t"}) == ('{"a": 1}', "t")


def test_cli_main_renders_a_memory_file(tmp_path: Path, capsys) -> None:
    """The script is a thin CLI over the shared renderer."""
    mem = tmp_path / "agent_memory.json"
    mem.write_text(json.dumps({"knowledge_graph": GRAPH}), encoding="utf-8")

    assert cli.main(["--json", str(mem), "--width", "60"]) == 0
    out = capsys.readouterr().out
    assert "knowledge graph  (4 sections, 4 entries)" in out
    assert "first fact" in out


def test_cli_main_out_flag_writes_utf8(tmp_path: Path) -> None:
    """--out writes the boxes as UTF-8, independent of the console code page."""
    mem = tmp_path / "agent_memory.json"
    mem.write_text(json.dumps({"knowledge_graph": GRAPH}), encoding="utf-8")
    out_file = tmp_path / "diagram.txt"

    assert cli.main(["--json", str(mem), "--width", "60", "--out", str(out_file)]) == 0
    text = out_file.read_text(encoding="utf-8")
    assert "\u25ba facts  (1)" in text, "box glyphs must survive the file write"
    assert "first fact" in text


def test_cli_main_section_flag_matches_render_section(tmp_path: Path, capsys) -> None:
    mem = tmp_path / "agent_memory.json"
    mem.write_text(json.dumps({"knowledge_graph": GRAPH}), encoding="utf-8")

    cli.main(["--json", str(mem), "--section", "facts"])
    out = capsys.readouterr().out
    assert out.strip() == render_section(GRAPH, "facts")
