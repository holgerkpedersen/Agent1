"""Optional rich-based rendering helpers for terminal output.

The REPL's plain ``print`` path leaves markdown source (``# headings``,
``**bold**``, fenced code blocks, tables) as raw text.  When the ``rich``
package is available we render the same text through ``rich.markdown.Markdown``
so headings, code, lists and tables are previewed in the terminal.  When rich
is missing we fall back to the legacy plain-text print so the agent keeps
working on minimal installs.

The same contract backs the ``help`` command's output:
``render_command_table`` draws the command list as a rich table and
``render_command_detail`` shows one command in a panel.  Both reproduce the
legacy plain-text layout byte for byte when rich is unavailable, so a minimal
install loses only the styling, never the information.
"""
from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Optional

try:  # pragma: no cover - exercised only when rich is installed
    import rich
    from rich.console import Console
    from rich.markdown import Markdown

    HAS_RICH = True
except Exception:  # pragma: no cover - rich optional
    rich = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment, misc]
    Markdown = None  # type: ignore[assignment, misc]
    HAS_RICH = False


def render_markdown(text: str, *, style: Optional[str] = None) -> None:
    """Print *text* rendered as markdown when rich is available.

    Falls back to a plain ``print`` otherwise.  *style* is an optional rich
    style applied to the whole block (used to keep the green success tint).
    Never raises: any rendering failure degrades to plain text.
    """
    if not text:
        return
    if not HAS_RICH:
        print(text)
        return
    try:
        # Resolve Console at call time so test patches of ``rich.console.Console``
        # (and the capsys swap of ``sys.stdout``) take effect.  rich's
        # module-global console caches the stream it saw at first use.
        from rich.console import Console as _Console

        console = _Console(file=sys.stdout)
        md = Markdown(text)
        if style:
            console.print(md, style=style)
        else:
            console.print(md)
    except Exception:
        print(text)


def _plain_command_table(rows: list[tuple[str, str]]) -> None:
    """Legacy plain-text command listing (unchanged layout)."""
    print("Available commands:")
    for name, synopsis in rows:
        print(f"  {name:<25} {synopsis}")


def _plain_grouped_table(
    rows: Sequence[tuple[str, str, str]],
    groups: Sequence[tuple[str, str]],
) -> None:
    """Plain fallback for the grouped listing (headings + aligned rows)."""
    headings = {key: heading for key, heading in groups}
    order = [key for key, _ in groups]
    current = None
    for name, synopsis, key in _sorted_by_group(rows, order):
        if key != current:
            if current is not None:
                print()
            print(headings.get(key, key))
            current = key
        print(f"  {name:<25} {synopsis}")


def _sorted_by_group(
    rows: Sequence[tuple[str, str, str]], order: Sequence[str]
) -> list[tuple[str, str, str]]:
    """Order *rows* by group position then name; unknown groups go last."""
    rank = {key: i for i, key in enumerate(order)}
    fallback = len(rank)
    return sorted(rows, key=lambda r: (rank.get(r[2], fallback), r[2], r[0]))


def render_command_table(
    rows: Sequence[tuple[str, str] | tuple[str, str, str]],
    *,
    title: str | None = None,
    groups: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Print the command list as a rich table, or the legacy plain listing.

    *rows* is ``(name, synopsis)`` pairs in the order they should appear, or
    ``(name, synopsis, group_key)`` triples.  When *groups* is given (``(key,
    heading)`` pairs) the triples are bucketed under a heading per group, in
    the order of *groups*; a key that is not listed sorts last.

    Falls back to the plain two-column listing when rich is unavailable, both
    for the flat and for the grouped layout.
    """
    if groups is not None:
        triples = [tuple(r) for r in rows if len(r) == 3]
        if not triples:  # nothing to group: keep the flat layout
            _plain_command_table([(r[0], r[1]) for r in rows])
            return
        _render_grouped_table(triples, groups, title)
        return
    if not HAS_RICH:
        _plain_command_table([(r[0], r[1]) for r in rows])
        return
    try:
        from rich.console import Console as _Console
        from rich.table import Table

        table = Table(
            title=title or "Available commands",
            title_justify="left",
            header_style="bold",
            pad_edge=False,
        )
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")
        for row in rows:
            table.add_row(row[0], row[1])
        _Console(file=sys.stdout).print(table)
    except Exception:
        _plain_command_table([(r[0], r[1]) for r in rows])


def _render_grouped_table(
    rows: Sequence[tuple[str, str, str]],
    groups: Sequence[tuple[str, str]],
    title: str | None,
) -> None:
    """Grouped listing: one heading per group, rows aligned underneath."""
    if not HAS_RICH:
        _plain_grouped_table(rows, groups)
        return
    try:
        from rich.console import Console as _Console
        from rich.table import Table

        headings = {key: heading for key, heading in groups}
        console = _Console(file=sys.stdout)
        if title:
            console.print(f"[bold]{title}[/bold]")
        current = None
        grid = None
        for name, synopsis, key in _sorted_by_group(rows, [k for k, _ in groups]):
            if key != current:
                if grid is not None:  # flush the group that just ended
                    console.print(grid, crop=False)
                    console.print()
                console.print(f"[bold]{headings.get(key, key)}[/bold]")
                grid = Table.grid(padding=(0, 2))
                grid.add_column(style="cyan", no_wrap=True)
                grid.add_column()
                current = key
            grid.add_row(name, synopsis)
        if grid is not None:
            console.print(grid, crop=False)
    except Exception:
        _plain_grouped_table(rows, groups)


def render_command_detail(name: str, lines: list[str]) -> None:
    """Print one command's help text in a rich panel, or the legacy listing."""
    if not HAS_RICH:
        _plain_command_detail(name, lines)
        return
    try:
        from rich.console import Console as _Console
        from rich.panel import Panel
        from rich.text import Text

        body = Text("\n".join(lines))
        _Console(file=sys.stdout).print(
            Panel(body, title=name, title_align="left", expand=False)
        )
    except Exception:
        _plain_command_detail(name, lines)


def _plain_command_detail(name: str, lines: list[str]) -> None:
    """Legacy plain-text detail view (unchanged layout)."""
    print(f"{name}:")
    for line in lines:
        print(f"  {line}")


__all__ = [
    "HAS_RICH",
    "render_markdown",
    "render_command_table",
    "render_command_detail",
]
