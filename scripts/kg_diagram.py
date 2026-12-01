"""Render the agent's knowledge graph as a UTF-8 box diagram.

Reads the persisted knowledge graph (``knowledge_graph`` inside the session's
``agent_memory.json``) and prints it as a tree in plain box-drawing characters,
so the graph can be inspected without starting the REPL and pasted into any
UTF-8 terminal or document.

The renderer itself lives in ``agent_core.kg_diagram``, because the REPL
command ``kg diagram`` shows the same tree for the in-memory graph.  This file
is only the CLI: it resolves the memory file, loads it and prints.

Usage:
    python scripts/kg_diagram.py                  # default session, full tree
    python scripts/kg_diagram.py --compact        # one line per entry
    python scripts/kg_diagram.py --section facts  # only that section
    python scripts/kg_diagram.py --session NAME   # a named session
    python scripts/kg_diagram.py --json FILE      # an explicit memory file
    python scripts/kg_diagram.py --width 72       # wrap value text at 72 cols
    python scripts/kg_diagram.py --clip 90        # truncate values at 90 chars
    python scripts/kg_diagram.py --check FILE     # verify a stored snapshot

``--check`` renders the live graph, compares it with the stored snapshot and
exits non-zero when they differ, so a stale ``docs/kg-diagram*.txt`` fails a
check instead of being discovered later.  Snapshot drift means: re-run with
``--out FILE`` and commit the result.  The comparison ignores the
machine-specific ``source:`` path and the line endings, so one checkout can
verify a snapshot committed from another.

The CLI is read-only: it never writes to the graph.  Sections follow the
canonical order used by ``agent_core.commands.kg_cmd.SECTIONS``; unknown
sections are still shown, after the canonical ones.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/kg_diagram.py`
    sys.path.insert(0, str(REPO_ROOT))

from agent_core.kg_diagram import load_graph, memory_path, render, render_section  # noqa: E402

#: Lines that legitimately differ between machines and so are not drift: they
#: name an absolute path, not the graph.  Compared by prefix.
_IGNORED_PREFIXES = ("source: ",)


def _comparable(text: str) -> list[str]:
    """Return the lines of *text* that carry graph content.

    Trailing blank lines, the CR of a CRLF checkout and the machine-specific
    ``source:`` line are dropped, so a snapshot committed on one machine
    verifies on another.
    """
    rows = [row.rstrip("\r") for row in text.splitlines()]
    rows = [row for row in rows if not row.startswith(_IGNORED_PREFIXES)]
    while rows and not rows[-1].strip():
        rows.pop()
    return rows


def _first_difference(expected: list[str], actual: list[str]) -> str:
    """Describe the first differing line between two line lists."""
    for number, (want, have) in enumerate(zip(expected, actual), start=1):
        if want != have:
            return f"line {number}:\n  expected: {want}\n  in file:  {have}"
    if len(expected) > len(actual):
        return f"line {len(actual) + 1} is missing (expected: {expected[len(actual)]})"
    extra = len(actual) - len(expected)
    return f"file has {extra} extra line(s), first: {actual[len(expected)]}"


def _check(snapshot: Path, text: str, hint: str) -> int:
    """Compare *text* with the stored *snapshot*; return 0 when identical."""
    try:
        stored = snapshot.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(
            f"stale: snapshot missing: {snapshot}\nRegenerate it with: {hint}",
            file=sys.stderr,
        )
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"stale: cannot read {snapshot}: {exc}", file=sys.stderr)
        return 1
    expected = _comparable(text)
    if expected == _comparable(stored):
        print(f"up to date: {snapshot} ({len(expected)} lines)")
        return 0
    print(
        f"stale: {snapshot} does not match the current graph.\n"
        f"{_first_difference(expected, _comparable(stored))}\n"
        f"Regenerate it with: {hint}",
        file=sys.stderr,
    )
    return 1


def _regenerate_hint(args: argparse.Namespace) -> str:
    """The exact command that recreates the snapshot *args.check* compares against.

    Built from the flags of this run rather than guessed from the stored file:
    the width cannot be recovered reliably, because a long unbreakable token
    overruns it.
    """
    parts = ["python", "scripts/kg_diagram.py"]
    if args.session:
        parts += ["--session", args.session]
    if args.json:
        parts += ["--json", args.json]
    if args.section:
        parts += ["--section", args.section]
    parts += ["--width", str(args.width)]
    if args.clip:
        parts += ["--clip", str(args.clip)]
    if args.compact:
        parts.append("--compact")
    parts += ["--out", args.check]
    return " ".join(parts)




def main(argv: list[str] | None = None) -> int:
    """Print the graph (or one section of it) and return an exit code."""
    ap = argparse.ArgumentParser(description="Render the agent knowledge graph.")
    ap.add_argument("--session", help="session id (default: 'default')")
    ap.add_argument("--json", help="explicit agent_memory.json path")
    ap.add_argument("--section", help="render only this section")
    ap.add_argument("--width", type=int, default=72, help="wrap width in columns")
    ap.add_argument(
        "--clip",
        type=int,
        default=None,
        help="truncate each value to N characters (default: no truncation)",
    )
    ap.add_argument(
        "--compact",
        action="store_true",
        help="put each key and value on one line instead of nesting them",
    )
    ap.add_argument(
        "--out",
        help="write the diagram to this file as UTF-8 (instead of stdout)",
    )
    ap.add_argument(
        "--check",
        metavar="FILE",
        help=(
            "compare against a stored snapshot instead of printing; exit 1 when "
            "it has drifted from the live graph"
        ),
    )
    args = ap.parse_args(argv)

    path = Path(args.json) if args.json else memory_path(args.session)
    graph = load_graph(path)
    if args.section:
        text = render_section(
            graph, args.section, width=args.width, clip=args.clip, compact=args.compact
        )
    else:
        text = render(
            graph,
            width=args.width,
            clip=args.clip,
            source=str(path),
            compact=args.compact,
        )
    if args.check:
        # Compare before any writing so a drifted snapshot is never overwritten.
        return _check(Path(args.check), text, _regenerate_hint(args))
    if args.out:
        # Write the file ourselves: a shell redirect would use the console code
        # page and mangle the box-drawing characters on Windows.
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out} ({len(text.splitlines())} lines, UTF-8)")
        return 0
    try:  # UTF-8 boxes on any console, even a cp1252 one
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
