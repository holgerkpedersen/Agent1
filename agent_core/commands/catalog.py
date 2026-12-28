"""Machine-readable catalogue of the registered REPL commands.

The terminal REPL discovers its commands from
:class:`~agent_core.commands.registry.CommandRegistry` — ``_register_commands``
in ``agent_core/cli/interactive.py`` is the single registration point, and the
banner, ``help`` and dispatch all read from it.  The dashboard chat needs the
*same* list (an opencode-style ``/`` slash menu in ``static/chat.html``); the
only thing it may not do is keep a second, hand-maintained copy, which would
drift the moment a command is added.

This module is the adapter: it turns a registry into plain dicts for JSON.

    >>> from agent_core.cli.interactive import _build_registry
    >>> names = [c["name"] for c in command_catalog(_build_registry())]
    >>> "read" in names and "kanban" in names
    True

Two derived facts are attached to every entry, because the browser must know
them to render honestly:

``needs_input``
    The command prompts on the terminal (``read_choice`` / ``read_input`` /
    ``read_stdin``).  Nothing is reading stdin behind an HTTP request, so the
    dashboard reports it as terminal-only instead of hanging the request until
    the socket times out (see ``chat_api`` for the guard).

``summary`` / ``usage``
    ``help_text`` is one line shaped ``"<usage> - <summary>"``; the menu wants
    the summary, the reference card wants both.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Dict, List, Pattern, Tuple

from .registry import CommandRegistry

#: Interactive prompts a command may use (see ``commands/base.py``).  Matched
#: against the command CLASS source: the helper is called by the class, so the
#: name appearing in its own module is what identifies a blocking command.
_INPUT_CALL: Pattern[str] = re.compile(r"\bread_(?:choice|input|stdin)\s*\(")

#: Summary separator inside ``help_text``.  Commands use either an ASCII
#: hyphen or an em dash (``kg add|show|remove ... — edit the knowledge graph``).
_SUMMARY_SEP: Pattern[str] = re.compile(r"\s+[-\u2014\u2013]\s+")

#: Per-CLASS cache of the stdin probe.  ``inspect.getsource`` is not free and
#: the answer can never change for a loaded class.
_NEEDS_INPUT_CACHE: Dict[type, bool] = {}


def needs_terminal_input(command: Any) -> bool:
    """True when *command* prompts on stdin and so cannot run in a browser.

    Best effort: if the source cannot be read (frozen/compiled install) the
    command is assumed safe.  A wrong ``False`` only means the request waits
    for a timeout; a wrong ``True`` would wrongly hide a usable command.
    """
    declared = getattr(command, "declared_needs_terminal_input", None)
    if declared is not None:
        # An explicit answer wins: the source probe cannot tell a mandatory
        # prompt from an optional picker that is skipped without a TTY.
        return bool(declared)
    cls = type(command)
    cached = _NEEDS_INPUT_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):  # pragma: no cover - frozen installs
        return False
    answer = bool(_INPUT_CALL.search(source))
    _NEEDS_INPUT_CACHE[cls] = answer
    return answer


def split_synopsis(help_text: str) -> tuple[str, str]:
    """Split ``help_text`` into ``(usage, summary)`` on the first separator.

    ``"read <path>        - Read a file"`` becomes ``("read <path>", "Read a
    file")``.  Text without a separator is its own usage and its own summary,
    so a terse command still renders something meaningful.
    """
    first_line = (help_text or "").strip()
    lines = first_line.splitlines()
    first_line = lines[0].strip() if lines else ""
    if not first_line:
        return "", ""
    match = _SUMMARY_SEP.search(first_line)
    if match is None:
        return first_line, first_line
    usage = first_line[: match.start()].strip()
    summary = first_line[match.end() :].strip()
    return usage, summary or usage


#: Display order of the command groups, and the heading each one gets in the
#: startup banner and in ``help``.  The banner used to print one flat list of
#: every command sorted by name, which buried ``read``/``write``/``search``
#: under a wall of output; the group order puts the commands a new session
#: reaches for first.
COMMAND_GROUPS: tuple[tuple[str, str], ...] = (
    ("files", "Files"),
    ("code", "Code"),
    ("work", "Work tracking"),
    ("llm", "Models & LLM"),
    ("session", "Session & memory"),
    ("system", "System"),
    ("other", "Other"),
)

#: Group membership by command name.  A name missing here lands in ``other``,
#: so a newly registered command is never dropped from either listing.
_GROUP_OF: Dict[str, str] = {
    "read": "files",
    "write": "files",
    "search": "files",
    "cleanup": "files",
    "git": "files",
    "run": "files",
    "paste": "files",
    "paste_image": "files",
    "analyze": "code",
    "plan": "code",
    "entities": "code",
    "taskplan": "code",
    "implement": "code",
    "fix": "code",
    "workflow": "code",
    "optimize": "code",
    "review": "code",
    "reconstruct": "code",
    "self_heal": "code",
    "propose": "code",
    "habits": "work",
    "issue": "work",
    "kanban": "work",
    "decide": "work",
    "model": "llm",
    "models": "llm",
    "multillm": "llm",
    "jev": "llm",
    "speculate": "llm",
    "subagent": "llm",
    "prompts": "llm",
    "demo_data": "llm",
    "memory": "session",
    "session": "session",
    "clear": "session",
    "kg": "session",
    "workspace": "session",
    "mode": "session",
    "display": "session",
    "transcript": "session",
    "mcp": "system",
    "doctor": "system",
    "perf": "system",
    "help": "other",
}


def group_of(name: str) -> str:
    """Return the group key for a command name (``other`` when unknown)."""
    return _GROUP_OF.get(str(name or "").strip().lower(), "other")


def command_groups(entries: List[Dict[str, Any]]) -> List[tuple[str, str, List[Dict]]]:
    """Bucket catalogue *entries* into ``(key, heading, entries)`` triples.

    Buckets come out in :data:`COMMAND_GROUPS` order and each bucket is sorted
    by name; empty buckets are dropped so the listing shows no empty heading.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {key: [] for key, _ in COMMAND_GROUPS}
    for entry in entries:
        buckets.setdefault(group_of(entry.get("name", "")), []).append(entry)
    grouped: List[tuple[str, str, List[Dict[str, Any]]]] = []
    for key, heading in COMMAND_GROUPS:
        members = buckets.get(key) or []
        if members:
            grouped.append((key, heading, sorted(members, key=lambda e: e["name"])))
    return grouped


def grouped_rows(registry: CommandRegistry) -> List[Tuple[str, str, str]]:
    """``(name, summary, group)`` triples for the grouped terminal listings.

    Same words as :func:`command_catalog`, minus the per-class stdin probe
    (the banner renders this for every command at startup, so it must not pay
    for ``inspect.getsource``).
    """
    rows: List[Tuple[str, str, str]] = []
    for name in sorted(registry.names()):
        command = registry.get(name)
        help_text = str(getattr(command, "help_text", "") or "").strip()
        _usage, summary = split_synopsis(help_text)
        rows.append((name, summary or name, group_of(name)))
    return rows


def command_catalog(registry: CommandRegistry) -> List[Dict[str, Any]]:
    """Return every registered command as a JSON-ready dict, sorted by name."""
    entries: List[Dict[str, Any]] = []
    for name in sorted(registry.names()):
        command = registry.get(name)
        if command is None:  # pragma: no cover - names() comes from the registry
            continue
        help_text = str(getattr(command, "help_text", "") or "").strip()
        usage, summary = split_synopsis(help_text)
        entries.append(
            {
                "name": name,
                "usage": usage,
                "summary": summary,
                "detail": help_text,
                "needs_input": needs_terminal_input(command),
            }
        )
    return entries


def catalog_for_agent(agent: Any) -> Dict[str, Any]:
    """Build the catalogue from a live agent's registry, never raising.

    The dashboard resolves its registry through the REPL builder, but a broken
    optional dependency (an import inside ``_register_commands``) must degrade
    to an empty menu, not a 500 on the chat page.
    """
    from agent_core.cli.interactive import _build_registry

    catalog = command_catalog(_build_registry())
    return {
        "commands": catalog,
        "count": len(catalog),
        "model": str(getattr(agent, "model_name", "") or "unloaded"),
    }


__all__ = [
    "COMMAND_GROUPS",
    "catalog_for_agent",
    "command_catalog",
    "command_groups",
    "group_of",
    "grouped_rows",
    "needs_terminal_input",
    "split_synopsis",
]
