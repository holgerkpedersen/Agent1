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

#: Box-drawing corner glyphs any rich border may use.  The *code* uses rich's
#: defaults -- ``Table`` box ``HEAVY_HEAD`` (┏━┳┓ … ┗┻┛) and ``Panel`` box
#: ``ROUNDED`` (╭─╮ … ╰─╯) -- but the console the tests run on decides which
#: glyphs are actually drawn: a legacy Windows console sets ``safe_box=True``,
#: and rich then substitutes the light box (┌──┬──┐ … └──┴──┘) because the
#: heavy glyphs are not encodable there.  Measured on this repo's host
#: (rich 15.0.0, win32): ``Table().box`` is ``HEAVY_HEAD`` while
#: ``Console().safe_box`` is True and the rendered table shows ``┌``.  So the
#: tests assert "a border was drawn", not one literal glyph -- the
#: box-drawing characters are the signal, the style is the console's choice.
_TOP_LEFT_CORNERS = "┏┌╭╔╓╒┍┎"
_BOTTOM_RIGHT_CORNERS = "┛┘╯╝╜╛┙┚"


def _drew_border(out: str) -> bool:
    """True when *out* contains a drawn box border, whatever the box style."""
    return any(c in out for c in _TOP_LEFT_CORNERS) and any(
        c in out for c in _BOTTOM_RIGHT_CORNERS
    )


# ---------------------------------------------------------------------------
# 1. The rich path: information survives the styling
# ---------------------------------------------------------------------------


def test_command_table_renders_rich_table_with_every_row(capsys) -> None:
    rows = [("alpha", "alpha <x> - first"), ("beta", "beta - second")]
    rich_render.render_command_table(rows)
    out = capsys.readouterr().out

    # A rich table draws a box border and a header row.
    assert _drew_border(out), f"expected a rich table, got: {out!r}"
    assert "Command" in out and "Description" in out
    for name, synopsis in rows:
        assert name in out, f"{name} missing from the table"
        assert synopsis.split(" - ")[0] in out


def test_command_detail_renders_panel_with_all_lines(capsys) -> None:
    rich_render.render_command_detail("alpha", ["alpha <x> - first", "  --flag"])
    out = capsys.readouterr().out

    assert _drew_border(out), f"expected a panel, got: {out!r}"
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
    assert not _drew_border(out), "the fallback must not emit box characters"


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
