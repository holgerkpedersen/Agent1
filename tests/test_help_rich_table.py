"""Regression tests for the rich-rendered ``help`` output.

``help`` used to print a fixed-width two-column list.  It now renders a rich
table (and a panel for a single command) when the ``rich`` package is
available, falling back to the exact legacy layout otherwise.

Two contracts matter and both are pinned here:

1. The rich path draws a table that still carries every command name and
   synopsis -- styling must never drop information.
2. The fallback is byte-identical to the pre-rich output, so a minimal
   install keeps the layout it always had.
"""

from __future__ import annotations

import asyncio

import agent_core.rich_render as rich_render
from agent_core.commands.help_cmd import HelpCommand


# ---------------------------------------------------------------------------
# 1. The rich path: information survives the styling
# ---------------------------------------------------------------------------


def test_command_table_renders_rich_table_with_every_row(capsys) -> None:
    rows = [("alpha", "alpha <x> - first"), ("beta", "beta - second")]
    rich_render.render_command_table(rows)
    out = capsys.readouterr().out

    # A rich table draws box characters and a header row.
    assert "┌" in out and "└" in out, f"expected a rich table, got: {out!r}"
    assert "Command" in out and "Description" in out
    for name, synopsis in rows:
        assert name in out, f"{name} missing from the table"
        assert synopsis.split(" - ")[0] in out


def test_command_detail_renders_panel_with_all_lines(capsys) -> None:
    rich_render.render_command_detail("alpha", ["alpha <x> - first", "  --flag"])
    out = capsys.readouterr().out

    assert "┌" in out and "└" in out, f"expected a panel, got: {out!r}"
    assert "alpha" in out
    assert "--flag" in out


def test_help_table_lists_registered_commands(capsys) -> None:
    asyncio.run(HelpCommand().execute([], None))
    out = capsys.readouterr().out

    for expected in ("help", "memory", "read", "write"):
        assert expected in out, f"{expected} missing from help output"


# ---------------------------------------------------------------------------
# 2. The fallback: byte-identical to the legacy plain layout
# ---------------------------------------------------------------------------


def test_command_table_falls_back_to_legacy_layout(capsys, monkeypatch) -> None:
    monkeypatch.setattr(rich_render, "HAS_RICH", False)
    rich_render.render_command_table([("alpha", "alpha <x> - first")])
    out = capsys.readouterr().out

    assert out == "Available commands:\n  alpha                     alpha <x> - first\n"
    assert "┌" not in out, "the fallback must not emit box characters"


def test_command_detail_falls_back_to_legacy_layout(capsys, monkeypatch) -> None:
    monkeypatch.setattr(rich_render, "HAS_RICH", False)
    rich_render.render_command_detail("alpha", ["alpha <x> - first", "--flag"])
    out = capsys.readouterr().out

    assert out == "alpha:\n  alpha <x> - first\n  --flag\n"


def test_render_never_raises_when_rich_breaks(capsys, monkeypatch) -> None:
    """A broken rich install must degrade to the plain layout, not crash."""

    def _boom(*_args, **_kwargs):
        raise RuntimeError("rich exploded")

    monkeypatch.setattr(rich_render, "HAS_RICH", True)
    monkeypatch.setitem(__import__("sys").modules, "rich.table", type(
        "_M", (), {"Table": _boom}
    ))
    rich_render.render_command_table([("alpha", "alpha - first")])
    out = capsys.readouterr().out

    assert "Available commands:" in out
    assert "alpha" in out
