"""Read back the prompts a session was asked (the ``prompts`` command's data).

A session keeps TWO independent records of what the user asked:

``<session>/turn_log.jsonl``
    One line per finished turn, written by
    :func:`agent_core.run_utils.append_turn_log`.  This is the durable record:
    it survives history trimming and holds up to 500 turns.  Each line keeps
    only the LAST 200 characters of the user's text (``user_input_tail``),
    because the log is observability, not a transcript.

``<session>/chat_history.json``
    The live conversation, so it still has the FULL prompt text — but only for
    the bounded window :func:`agent_core.history_compaction._trim_chat_history`
    keeps.  Older prompts are replaced there by a ``[context compaction]``
    note, which is exactly why the turn log cannot be ignored.

:func:`prompts_for_session` therefore joins the two: the turn log decides
*what* was asked and *when*; the chat history restores the full text wherever
the window still covers it.  :func:`format_table` renders the result as the
plain-text table the REPL prints.

Everything here is read-only and never raises on a missing/half-written file:
a session that was never used simply yields no prompts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from agent_core.session import DEFAULT_SESSION_ID, slugify
from agent_core.session.store import list_sessions, paths_for

__all__ = [
    "PromptEntry",
    "clip_cell",
    "format_summary",
    "format_table",
    "normalize_session_id",
    "prompts_for_session",
    "session_prompt_table",
]

#: Prefix the history compactor writes when it drops older messages.  Such a
#: "user" message is a machine note, not something the user typed, so it must
#: never show up as a prompt.
_COMPACTION_MARKER = "[context compaction]"

#: Column separator used by :func:`format_table` (matches ``session list``).
_GAP = "  "


@dataclass(frozen=True)
class PromptEntry:
    """One prompt the user sent in one session."""

    session: str
    index: int
    ts: str
    text: str
    #: True when *text* is the complete prompt, False when only the recorded
    #: 200-character tail is known (older turn, no longer in chat history).
    full: bool = False
    files: tuple[str, ...] = ()

    @property
    def time_label(self) -> str:
        """``2026-12-05T13:06:49+00:00`` -> ``12-05 13:06`` (``-`` when absent)."""
        raw = str(self.ts or "").strip()
        if "T" in raw and len(raw) >= 16:
            date, _, clock = raw.partition("T")
            return f"{date[-5:]} {clock[:5]}"
        return raw[:16] or "-"


def normalize_session_id(name: str) -> str:
    """Slug a user-supplied session name the way the session layer does."""
    raw = str(name or "").strip()
    if not raw or raw == DEFAULT_SESSION_ID:
        return DEFAULT_SESSION_ID
    return slugify(raw)


# ── raw readers ────────────────────────────────────────────────────────────


def _load_turn_rows(path: str | Path) -> list[dict[str, Any]]:
    """Parse ``turn_log.jsonl``, skipping blank and broken lines."""
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue  # half-written last line (append is not atomic)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _load_user_texts(path: str | Path) -> list[str]:
    """Full user prompts still present in the session's chat history."""
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    texts: list[str] = []
    for message in data:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = str(message.get("content") or "")
        if not text.strip() or text.lstrip().startswith(_COMPACTION_MARKER):
            continue
        texts.append(text)
    return texts


# ── joining the two records ────────────────────────────────────────────────


def _recover_full_text(entries: list[PromptEntry], texts: Sequence[str]) -> None:
    """Replace recorded tails with full prompts, in place.

    Walks both sequences from the END: the chat history holds the *newest*
    window, so a forward walk would pair the log's first (already trimmed)
    turn with the window's first prompt and mis-align everything after it.
    """
    i = len(entries) - 1
    j = len(texts) - 1
    while i >= 0 and j >= 0:
        tail = entries[i].text.strip()
        candidate = texts[j].strip()
        if tail and candidate.endswith(tail):
            entries[i] = replace(entries[i], text=candidate, full=True)
            i -= 1
            j -= 1
        else:
            j -= 1  # a prompt the turn log no longer holds (log trimmed)


def prompts_for_session(session_id: str) -> list[PromptEntry]:
    """Every prompt recorded for *session_id*, oldest first.

    The turn log is the source of truth for order/time; the chat history
    supplies full text.  A session with no turn log (created before the log
    existed) falls back to the prompts the chat history still holds.
    """
    sid = normalize_session_id(session_id)
    paths = paths_for(sid)
    rows = _load_turn_rows(paths.turn_log_path)
    entries: list[PromptEntry] = []
    for row in rows:
        text = str(row.get("user_input_tail") or "")
        files = row.get("mutated_files") or []
        if not text.strip() and not files:
            continue  # metadata-only line (e.g. a resumed/empty turn)
        entries.append(
            PromptEntry(
                session=sid,
                index=len(entries) + 1,
                ts=str(row.get("ts") or ""),
                text=text,
                files=tuple(str(f) for f in files if str(f).strip()),
            )
        )

    texts = _load_user_texts(paths.chat_history_path)
    if entries:
        _recover_full_text(entries, texts)
        return entries

    # No turn log: fall back to whatever the chat history window still has.
    return [
        PromptEntry(session=sid, index=n, ts="", text=text, full=True)
        for n, text in enumerate(texts, start=1)
    ]


def session_prompt_table(
    session_ids: Iterable[str] | None = None,
    *,
    limit: int = 20,
) -> list[PromptEntry]:
    """Prompts of several sessions, trimmed to the newest *limit* each.

    ``limit <= 0`` means "everything".  The result is ordered by timestamp
    (a combined chronological view); entries whose time is unknown sort first.
    """
    ids = (
        list(session_ids)
        if session_ids is not None
        else [meta.id for meta in list_sessions()]
    )
    combined: list[PromptEntry] = []
    for sid in ids:
        entries = prompts_for_session(sid)
        combined.extend(entries[-limit:] if limit > 0 else entries)
    return sorted(combined, key=lambda e: (e.ts or "", e.session, e.index))


# ── rendering ──────────────────────────────────────────────────────────────


def clip_cell(text: str, width: int) -> str:
    """Flatten *text* to one line and cut it to *width* columns (``…``)."""
    flat = " ".join(str(text or "").split())
    if width <= 0:
        return flat
    if len(flat) <= width:
        return flat
    if width == 1:
        return flat[:1]
    return flat[: width - 1] + "…"


def _column_widths(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[int]:
    return [
        max(len(str(row[i])) for row in [*rows, header])
        for i in range(len(header))
    ]


def format_table(
    entries: Sequence[PromptEntry],
    *,
    show_session: bool = False,
    max_cell: int = 80,
    prefix: str = "  ",
) -> list[str]:
    """Render *entries* as the aligned prompt table (header + rows).

    The prompt column is capped at *max_cell* so one long prompt cannot push
    every other column off the screen; ``prompts show`` prints the full text.
    Returns an empty list when there is nothing to show.
    """
    if not entries:
        return []
    header = ["#", "TIME"]
    if show_session:
        header.append("SESSION")
    header += ["PROMPT", "FILES"]
    rows: list[list[str]] = []
    for entry in entries:
        row = [str(entry.index), entry.time_label]
        if show_session:
            row.append(entry.session)
        row.append(clip_cell(entry.text, max_cell))
        row.append(str(len(entry.files)) if entry.files else "-")
        rows.append(row)
    widths = _column_widths(header, rows)
    lines = [
        prefix + _GAP.join(h.ljust(widths[i]) for i, h in enumerate(header)),
        prefix + _GAP.join("-" * width for width in widths),
    ]
    for row in rows:
        lines.append(
            prefix
            + _GAP.join(str(value).ljust(widths[i]) for i, value in enumerate(row))
        )
    return lines


def format_summary(
    shown: int,
    total: int,
    *,
    label: str,
    limit: int,
) -> str:
    """One-line trailer: how many of how many prompts the table shows.

    ``--limit`` is applied PER SESSION, so the hint names that explicitly -
    otherwise "raise it with --limit <total>" would look like a promise to
    show rows that belong to another session.
    """
    line = f"  {shown} of {total} prompt(s) - {label}"
    if limit > 0 and total > shown:
        line += (
            f". Showing the newest {limit} per session;"
            f" 'prompts --limit 0' shows all."
        )
    return line
