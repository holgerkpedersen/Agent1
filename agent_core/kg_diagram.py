"""Render the agent's knowledge graph as a UTF-8 box diagram.

The knowledge graph lives in the session's ``agent_memory.json`` under the
``knowledge_graph`` key, with the schema the ``kg`` command writes
(``{section: {key: {"value", "ts"}}}``).  This module turns that mapping into a
tree of plain box-drawing characters, so the graph can be read without asking
per section, and pasted into any UTF-8 terminal or document.

It is shared by two callers:

* ``kg diagram`` — the REPL command (``agent_core.commands.kg_cmd``), which
  renders the in-memory graph, i.e. exactly what the turn is using;
* ``scripts/kg_diagram.py`` — the standalone CLI, which renders a graph read
  from an on-disk memory file (useful when the agent is not running).

Rendering is read-only: nothing here writes to the graph.  Sections follow the
canonical order used by ``agent_core.commands.kg_cmd.SECTIONS``; unknown
sections are still shown, after the canonical ones, so a hand-added section is
never hidden.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

#: Canonical section order (see agent_core.commands.kg_cmd.SECTIONS).
SECTIONS = ("facts", "files", "tags", "symbols")

#: Tree glyphs.
TEE = "\u251c\u2500\u2500 "        # "├── "
ELBOW = "\u2514\u2500\u2500 "      # "└── "
PIPE = "\u2502   "                # "│   "
BLANK = "    "
HEAD = "\u25ba"                   # section header (right-pointing triangle)
DASH = " \u2014 "                 # key — value separator in compact mode
DOT = "\u00b7 "                   # timestamp marker
ELLIPSIS = "\u2026"

#: Glyph width: 4 columns of key branch + 4 columns of value branch.
_INDENT = 8


def memory_path(session: str | None = None) -> Path:
    """Resolve the ``agent_memory.json`` path for *session* (default session)."""
    from agent_core.session.store import paths_for

    return Path(paths_for(session or "default").agent_memory_path)


def load_graph(path: Path) -> dict[str, Any]:
    """Load the ``knowledge_graph`` mapping from a memory file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return {}
    graph = data.get("knowledge_graph") if isinstance(data, dict) else None
    return graph if isinstance(graph, dict) else {}


def _entry_value(raw: Any) -> tuple[str, str]:
    """Return ``(text, timestamp)`` for one stored entry."""
    if isinstance(raw, dict):
        value = raw.get("value", "")
        ts = str(raw.get("ts") or "")
    else:  # hand-edited / legacy bare value
        value, ts = raw, ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text, ts


def _section_order(graph: dict[str, Any]) -> list[str]:
    """Canonical sections first, then any extra mapping section, alphabetically."""
    known = [s for s in SECTIONS if isinstance(graph.get(s), dict)]
    extra = sorted(
        s for s, v in graph.items() if s not in SECTIONS and isinstance(v, dict)
    )
    return known + extra


def _wrap(text: str, width: int) -> list[str]:
    """Wrap *text* at word boundaries without splitting code identifiers.

    Values are full of ``agent_core/commands/implement_safety.py``-style tokens;
    breaking one in half makes the diagram unreadable (and un-greppable), so a
    long token is allowed to overrun the width instead of being sliced.
    """
    return (
        textwrap.wrap(
            text,
            width=max(20, width),
            break_long_words=False,
            break_on_hyphens=False,
        )
        or [""]
    )


def _clip(text: str, limit: int | None) -> str:
    """Shorten *text* to *limit* characters with an ellipsis marker."""
    if limit and len(text) > limit:
        return text[:limit].rstrip() + ELLIPSIS
    return text


def _entry_block(
    key: str, raw: Any, width: int, clip: int | None, last: bool
) -> list[str]:
    """Nested block: the key node, then its value and timestamp as children."""
    under = BLANK if last else PIPE
    text, ts = _entry_value(raw)
    lines = [f"{ELBOW if last else TEE}{key}"]
    chunks = _wrap(_clip(text, clip), width)
    value_branch = TEE if ts else ELBOW  # keep the elbow for the timestamp
    for ci, chunk in enumerate(chunks):
        branch = value_branch if ci == len(chunks) - 1 else TEE
        lines.append(f"{under}{branch}{chunk}")
    if ts:
        lines.append(f"{under}{ELBOW}{DOT}{ts}")
    return lines


def _entry_line(
    key: str, raw: Any, width: int, clip: int | None, last: bool
) -> list[str]:
    """Compact block: ``key — value`` on one node, hanging indent when wrapped."""
    text, ts = _entry_value(raw)
    head = f"{key}{DASH}"
    chunks = _wrap(_clip(text, clip), max(20, width - len(head)))
    if ts:  # keep the timestamp atomic instead of splitting it mid-way
        tail = f"{DOT}{ts}"
        if len(chunks[-1]) + 1 + len(tail) <= width:
            chunks[-1] = f"{chunks[-1]} {tail}".lstrip()
        else:
            chunks.append(tail)
    branch = ELBOW if last else TEE
    hang = BLANK if last else PIPE
    out = [f"{branch}{head}{chunks[0]}"]
    out.extend(f"{hang}{BLANK}{c}" for c in chunks[1:])
    return out


def render_entries(
    items: list[tuple[str, Any]],
    width: int = 68,
    clip: int | None = None,
    compact: bool = False,
) -> list[str]:
    """Render ``(key, raw)`` pairs as child nodes of one section header."""
    body_width = max(20, width - _INDENT)
    build = _entry_line if compact else _entry_block
    lines: list[str] = []
    for index, (key, raw) in enumerate(items):
        last = index == len(items) - 1
        lines.extend(build(key, raw, body_width, clip, last))
    return lines


def render_section(
    graph: dict[str, Any],
    section: str,
    width: int = 68,
    clip: int | None = None,
    compact: bool = False,
) -> str:
    """Render a single *section* (header + entries), not the whole graph.

    Used by ``kg diagram <section>``: the full tree is the better view, but a
    section with long values is easier to read on its own.
    """
    entry = graph.get(section)
    if not isinstance(entry, dict):
        return f"knowledge graph: no section {section!r}"
    items = list(entry.items())
    lines = [f"{HEAD} {section}  ({len(items)})"]
    lines.extend(render_entries(items, width=width, clip=clip, compact=compact))
    return "\n".join(lines)


def render(
    graph: dict[str, Any],
    width: int = 68,
    clip: int | None = None,
    source: str = "",
    compact: bool = False,
) -> str:
    """Render *graph* as a UTF-8 tree diagram.

    Sections are headers (``▸ facts  (23)``); each entry is a node holding its
    value (wrapped at *width*) and its timestamp, or — with *compact* — the
    value on the same line, which keeps a large graph skimmable.
    """
    sections = _section_order(graph)
    if not sections:
        return "knowledge graph: empty (nothing recorded with 'kg add' yet)"

    entries = sum(len(graph[s]) for s in sections)
    lines = [f"knowledge graph  ({len(sections)} sections, {entries} entries)"]
    if source:
        lines.append(f"source: {source}")
    lines.append("")
    for index, section in enumerate(sections):
        items = list(graph[section].items())
        if index:
            lines.append("")
        lines.append(f"{HEAD} {section}  ({len(items)})")
        lines.extend(render_entries(items, width=width, clip=clip, compact=compact))
    return "\n".join(lines)
