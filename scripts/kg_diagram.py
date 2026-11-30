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
