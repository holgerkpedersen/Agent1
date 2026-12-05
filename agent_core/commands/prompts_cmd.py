"""``prompts`` command - list the prompts a session was asked, as a table.

``session list`` says *which* sessions exist and how many turns each has, but
nothing ever showed the actual prompts.  Reading ``chat_history.json`` by hand
does not work either: the compactor trims that window, so older prompts are
gone from it (only ``turn_log.jsonl`` still knows they happened).  This command
joins both records (see :mod:`agent_core.prompt_history`) and prints a table.

Usage::

    prompts                          Prompts of the current session (newest 20)
    prompts <session>                Prompts of that named session
    prompts all                      Every session combined, oldest -> newest
    prompts show <n>                 Full text of row <n> of the current view
    prompts <session> show <n>       Same, for a named session / ``all``
    prompts --limit 50               Show 50 rows per session (0 = all)
    prompts --full                   Do not truncate the prompt column

Read-only: it touches no state and prompts on nothing, so it also works from
the dashboard's ``/prompts`` slash entry.
"""

from __future__ import annotations

from dataclasses import dataclass, replace, field
from typing import TYPE_CHECKING

from agent_core.prompt_history import (
    PromptEntry,
    format_summary,
    format_table,
    normalize_session_id,
    prompts_for_session,
    session_prompt_table,
)
from agent_core.session import list_sessions

from .base import Command

if TYPE_CHECKING:  # pragma: no cover - typing only
    from agent import Agent

#: Rows shown per session when no ``--limit`` is given.
DEFAULT_LIMIT = 20

#: Default cap for the prompt column (see ``format_table``).
DEFAULT_CELL = 80

#: Pseudo-session names that select something other than a session id.
_CURRENT = ("current", "now", "here")
_EVERY = ("all", "*", "any")


@dataclass
class _Args:
    """Parsed ``prompts`` arguments (one pass, no order dependence)."""

    positionals: list[str] = field(default_factory=list)
    limit: int = DEFAULT_LIMIT
    full: bool = False
    show: str | None = None
    show_requested: bool = False
    error: str | None = None


def _parse_args(args: list[str]) -> _Args:
    """Parse ``prompts`` arguments.

    Index-based on purpose: ``prompts tester show 2`` must pair ``show`` with
    ``2``, not with the session name that happens to sit before it.
    """
    out = _Args()
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--full":
            out.full = True
        elif token == "--limit":
            if index + 1 >= len(args):
                out.error = "--limit needs a number (0 = all)."
                return out
            out.limit, out.error = _as_limit(args[index + 1])
            if out.error:
                return out
            index += 1
        elif token.startswith("--limit="):
            out.limit, out.error = _as_limit(token.split("=", 1)[1])
            if out.error:
                return out
        elif token == "show":
            out.show_requested = True
            if index + 1 < len(args):
                out.show = args[index + 1]
                index += 1
        else:
            out.positionals.append(token)
        index += 1
    return out


def _as_limit(value: str) -> tuple[int, str | None]:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return DEFAULT_LIMIT, f"'{value}' is not a number of prompts."
    if parsed < 0:
        return DEFAULT_LIMIT, "--limit cannot be negative (0 means all)."
    return parsed, None


def _resolve_scope(
    target: str | None, agent: "Agent"
) -> tuple[str, list[str], str, str | None]:
    """Map the target token to ``(scope, session_ids, label, error)``."""
    current = str(getattr(agent, "session_id", "") or "default")
    known = [meta.id for meta in list_sessions()]

    if target is None or target.strip().lower() in _CURRENT:
        return "one", [normalize_session_id(current)], f"session '{current}'", None
    if target.strip().lower() in _EVERY:
        return "all", known, f"all sessions ({len(known)})", None

    sid = normalize_session_id(target)
    if sid not in known:
        available = ", ".join(sorted(known)) or "none"
        return "", [], "", f"Unknown session '{target}'. Known: {available}"
    return "one", [sid], f"session '{sid}'", None


def _renumber(entries: list[PromptEntry]) -> list[PromptEntry]:
    """Number the displayed rows 1..N, so ``show <n>`` matches the table."""
    return [replace(entry, index=pos) for pos, entry in enumerate(entries, start=1)]


class PromptsCommand(Command):
    """Show the prompts of the current (or a named) session as a table."""

    #: Read-only and non-interactive: the dashboard may serve it too.
    declared_needs_terminal_input = False

    @property
    def name(self) -> str:
        return "prompts"

    @property
    def help_text(self) -> str:
        return (
            "prompts [current|<session>|all] [show <n>] [--limit N] [--full] - "
            "Table of the prompts a session was asked"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        parsed = _parse_args(list(args))
        if parsed.error:
            self.error(parsed.error)
            return True
        if len(parsed.positionals) > 1:
            self.error(
                f"Unexpected argument '{parsed.positionals[1]}'. {self.help_text}"
            )
            return True

        target = parsed.positionals[0] if parsed.positionals else None
        scope, session_ids, label, error = _resolve_scope(target, agent)
        if error:
            self.error(error)
            return True

        total = sum(len(prompts_for_session(sid)) for sid in session_ids)
        entries = _renumber(session_prompt_table(session_ids, limit=parsed.limit))

        if parsed.show_requested:
            self._show(entries, parsed.show, label)
            return True
        if not entries:
            print(f"  No prompts recorded for {label}.")
            return True

        for line in format_table(
            entries,
            show_session=scope == "all",
            max_cell=0 if parsed.full else DEFAULT_CELL,
        ):
            print(line)
        print(format_summary(len(entries), total, label=label, limit=parsed.limit))
        if not parsed.full and any(not entry.full for entry in entries):
            print("  '…' marks a truncated prompt; 'prompts show <n>' prints it.")
        return True

    # -- rendering -------------------------------------------------------

    def _show(self, entries: list[PromptEntry], raw: str | None, label: str) -> None:
        """Print one row of the current view verbatim."""
        if raw is None:
            self.error("Usage: prompts show <n>")
            return
        try:
            wanted = int(str(raw).strip())
        except (TypeError, ValueError):
            self.error(f"'{raw}' is not a row number. {self.help_text}")
            return
        chosen = next((e for e in entries if e.index == wanted), None)
        if chosen is None:
            self.error(
                f"No row {wanted} in {label} (the table shows {len(entries)} rows)."
            )
            return
        print(f"  {label} - prompt #{chosen.index}  {chosen.time_label}")
        print("  " + "-" * 60)
        if not chosen.full:
            print(
                f"  [only the last {len(chosen.text)} chars were kept "
                "in turn_log.jsonl]"
            )
        for line in str(chosen.text).splitlines() or [""]:
            print(f"  {line}")
        if chosen.files:
            print(f"  files: {', '.join(chosen.files)}")
