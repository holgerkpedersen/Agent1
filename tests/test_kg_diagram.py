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


# --- --check: fail when a stored snapshot has drifted from the live graph -----


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Write a memory file and a snapshot that matches it exactly."""
    mem = tmp_path / "agent_memory.json"
    mem.write_text(json.dumps({"knowledge_graph": GRAPH}), encoding="utf-8")
    snap = tmp_path / "diagram.txt"
    assert cli.main(["--json", str(mem), "--width", "60", "--out", str(snap)]) == 0
    return mem, snap


def test_cli_check_passes_when_snapshot_is_current(tmp_path: Path) -> None:
    mem, snap = _write_pair(tmp_path)
    assert cli.main(["--json", str(mem), "--width", "60", "--check", str(snap)]) == 0


def test_cli_check_fails_when_graph_gained_an_entry(tmp_path: Path, capsys) -> None:
    """The real drift: a new 'kg add' makes the stored snapshot stale."""
    mem, snap = _write_pair(tmp_path)
    grown = dict(GRAPH, facts=dict(GRAPH["facts"], two={"value": "new", "ts": ""}))
    mem.write_text(json.dumps({"knowledge_graph": grown}), encoding="utf-8")

    assert cli.main(["--json", str(mem), "--width", "60", "--check", str(snap)]) == 1
    err = capsys.readouterr().err
    assert "stale" in err
    # The first differing line is the summary, which carries the entry count.
    assert "5 entries" in err and "4 entries" in err
    assert "Regenerate" in err, "the report must say how to fix the drift"


def test_cli_check_fails_when_snapshot_is_missing(tmp_path: Path, capsys) -> None:
    mem, _ = _write_pair(tmp_path)
    missing = tmp_path / "absent.txt"
    assert cli.main(["--json", str(mem), "--check", str(missing)]) == 1
    assert "missing" in capsys.readouterr().err


def test_cli_check_tolerates_crlf_snapshots(tmp_path: Path) -> None:
    """A Windows checkout stores CRLF; that is not drift."""
    mem, snap = _write_pair(tmp_path)
    snap.write_bytes(snap.read_bytes().replace(b"\r\n", b"\n"))
    assert cli.main(["--json", str(mem), "--width", "60", "--check", str(snap)]) == 0
    snap.write_bytes(snap.read_bytes().replace(b"\n", b"\r\n"))
    assert cli.main(["--json", str(mem), "--width", "60", "--check", str(snap)]) == 0


def test_cli_check_ignores_the_absolute_source_line(tmp_path: Path) -> None:
    """The source line names a machine-specific path, so it is not drift."""
    mem, snap = _write_pair(tmp_path)
    text = snap.read_text(encoding="utf-8")
    assert "source: " in text
    snap.write_text(
        "\n".join(
            "source: D:\\somewhere\\else\\agent_memory.json"
            if row.startswith("source: ")
            else row
            for row in text.splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli.main(["--json", str(mem), "--width", "60", "--check", str(snap)]) == 0


def test_cli_check_hint_repeats_the_exact_flags(tmp_path: Path, capsys) -> None:
    """The hint must be the command that reproduces the snapshot, not a guess.

    The width cannot be recovered from a snapshot (one long unbreakable token
    overruns it), so the hint echoes the flags of this run.
    """
    mem, snap = _write_pair(tmp_path)
    grown = dict(GRAPH, facts=dict(GRAPH["facts"], two={"value": "new", "ts": ""}))
    mem.write_text(json.dumps({"knowledge_graph": grown}), encoding="utf-8")

    assert (
        cli.main(
            ["--json", str(mem), "--width", "60", "--clip", "40", "--check", str(snap)]
        )
        == 1
    )
    err = capsys.readouterr().err
    hint = next(row for row in err.splitlines() if "Regenerate" in row)
    assert "--width 60" in hint
    assert "--clip 40" in hint
    assert f"--out {snap}" in hint
    assert str(mem) in hint


# --- the snapshots in docs/ are committed evidence, so they must not drift ----


def test_docs_snapshots_are_current() -> None:
    """``docs/kg-diagram*.txt`` must match the live graph, line for line.

    Reads the repo-root ``agent_memory.json`` directly: the autouse conftest
    fixture redirects ``AGENT_MEMORY_JSON_PATH`` into ``tmp_path``, so
    ``memory_path()`` would point at an empty temp file here.  The memory file
    is not tracked by git, so this guard only has teeth in a developer
    workspace that recorded a graph; elsewhere it skips.
    """
    import pytest

    live = ROOT / "agent_memory.json"
    if not live.exists():
        pytest.skip("agent_memory.json is not present (untracked runtime state)")
    if not load_graph(live):
        pytest.skip("no knowledge graph recorded in this workspace")

    for name, compact in (("kg-diagram.txt", False), ("kg-diagram-compact.txt", True)):
        snapshot = ROOT / "docs" / name
        if not snapshot.exists():
            pytest.skip(f"{snapshot} is not present")
        # Reuse the CLI's own comparison, so this test cannot drift from it.
        assert (
            cli.main(
                ["--json", str(live), "--width", "68", "--check", str(snapshot)]
                + (["--compact"] if compact else [])
            )
            == 0
        ), f"{name} has drifted from the knowledge graph"
