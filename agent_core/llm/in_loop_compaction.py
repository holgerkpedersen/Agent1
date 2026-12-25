"""In-loop context compaction for the tool-calling loop.

Extracted from :mod:`agent_core.llm.tool_loop` (research Finding 5: that
module had reached 162 KB / 3,430 lines).  This is the decision
#B-5-compact seam: the loop drops the oldest closed tool-exchange prefix
once the live message list grows past a bound, so a long autonomous/NLP
task does not ship the entire (ever-growing) transcript to the model on
every iteration (which made LM Studio's per-iteration prefill crawl and
trip ``LMSTUDIO_CHAT_TIMEOUT``).

Pure functions on message lists (no LLM call, no I/O), so the whole seam is
unit-testable without a loop runner.  Everything here is re-exported by
``agent_core.llm.tool_loop``, which keeps the historical import surface.
"""

from __future__ import annotations

import json
from typing import Any

from agent_core.constants import LOOP_NOTE_TAG_KEY

#: Trace guard label for in-run context compaction (decision #B-5-compact):
#: the loop drops the oldest closed tool-exchange prefix once the live message
#: list grows past a bound, so a long autonomous/NLP task does not ship the
#: entire (ever-growing) transcript to the model on every iteration (which is
#: what made LM Studio's per-iteration prompt processing crawl from 0% to 90%
#: over ~10 minutes and trip the ``LMSTUDIO_CHAT_TIMEOUT`` socket cap — the
#: disconnect symptom).
GUARD_COMPACT = "in_loop_compact"

#: In-run compaction bounds (decision #B-5-compact).  Deliberately looser than
#: the persistence-time trim in agent.py — the goal is NOT to fit a small
#: window but to stop UNBOUNDED growth that makes every iteration slower and
#: eventually exhausts even a 600k-token context (and trips LM Studio's
#: ``LMSTUDIO_CHAT_TIMEOUT`` socket cap during prefill).  A single huge
#: read/write message can still dwarf the count cap, so a char budget backs it.
_IN_LOOP_MAX_MESSAGES = 80
#: ~250k chars ≈ ~62k tokens — leaves plenty of headroom under the 600k
#: context window for the system prompt, the live tool calls, and generation.
#: When the model's REAL context window is known (``context_limit_tokens``,
#: extracted from the provider — e.g. LM Studio's native /models
#: ``max_context_length``), the effective budget is
#: ``min(this, char_budget_for_limit(window))``: a small NPU window shrinks
#: the budget so the prompt always fits, while a huge window keeps this
#: anti-bloat default (a 1M-token window must not legitimise megabyte
#: prompts that make every iteration's prefill crawl into the socket
#: timeout).
_IN_LOOP_CHAR_BUDGET = 250_000

#: Injected as a "user" message (strict chat templates reject mid-conversation
#: system roles) when a closed prefix is compacted away.  Tells the model the
#: dropped history was summarized so it does not think context was lost silently.
#: Appended to ``injected_notes`` so it is stripped from the persisted history
#: at run end (consistent with the other steering notes).
_COMPACT_NOTE = (
    "CONTEXT NOTE: {dropped} older exchange(s) were compacted to save context"
    "{summary_clause}. Continue from the most recent messages — do "
    "not ask to re-read what was compacted."
)

#: Tag value marking the compaction-note message so it is filtered BY TAG when
#: a second compaction replaces it — never by content prefix, which would also
#: drop a legitimate user prompt or tool result that happens to start with
#: "CONTEXT NOTE:".  The key is LOOP_NOTE_TAG_KEY: sanitize_message_roles pops
#: it at the provider payload boundary (the tag never reaches a gateway), and
#: the run-end strip still matches on content via ``injected_notes``.
_COMPACT_NOTE_TAG = "compact"

_SUMMARIZE_INSTRUCTION = (
    "Condense the following tool-call exchange history into a single dense "
    "working-memory note (key files touched, findings, decisions, open "
    "questions). Be factual and concise; output only the note:\n"
)
#: Bound on the serialised dropped-prefix sent to the summarizer.  Without it
#: the summarize call re-sends the very history we are evicting, so a 400KB
#: tool result produced a 400KB summarize prompt (the timeout this feature
#: exists to prevent).
_SUMMARIZE_MAX_CHARS = 20_000

#: Note used when the no-refusal SHRINK fallback ran (instead of the regular
#: drop-a-prefix note): nothing was dropped, older contents were truncated
#: IN PLACE, so the wording must say so and promise the rest is intact.
_COMPACT_SHRINK_NOTE = (
    "CONTEXT NOTE: the working set exceeded the context budget; the largest "
    "older tool outputs were truncated in place (re-run a tool if you need "
    "their full output again). The task prompt and recent messages are intact."
)

#: Messages at or below this size are never worth shrinking (stubbing them
#: saves nothing and would only destroy information).
_SHRINK_MIN_CHARS = 1_000

#: Last-resort keep size for the NEWEST exchange's contents (its bytes are
#: what the model is answering from right now — truncating them is a final
#: fallback, never a first move).
_SHRINK_NEWEST_KEEP = 2_000

#: Final-resort keep size for the FIXED part (the leading system prompt and
#: the leading task-prompt user message).  They used to be untouchable, which
#: made a fat task prompt — e.g. an autonomous issue list dumped verbatim —
#: an instant hard failure: nothing left to shrink, so the loop raised
#: ``RuntimeError`` and the whole run died with ``generate_failed``.  A long
#: prompt is now truncated (marked, roles/ids intact) instead of killing the
#: run; only a budget smaller than this keep size stays fatal.
_SHRINK_HEAD_KEEP = 4_000


def _message_size(message: dict[str, Any]) -> int:
    """Rough character size of one chat message (for the in-run char budget)."""
    size = 0
    for value in message.values():
        if isinstance(value, str):
            size += len(value)
        elif isinstance(value, list):
            try:
                size += len(json.dumps(value, default=str))
            except Exception:  # pragma: no cover - defensive
                size += len(str(value))
        else:
            size += len(str(value))
    return size


def _total_chars(messages: list[dict[str, Any]]) -> int:
    """Sum of :func:`_message_size` over *messages*."""
    return sum(_message_size(m) for m in messages)


def _schema_chars(tools: list[dict[str, Any]] | None) -> int:
    """Character size of the tool schemas sent with every request.

    The schemas are part of the prompt the provider counts against its context
    window, so the in-run message budget must leave room for them.
    """
    if not tools:
        return 0
    try:
        return len(json.dumps(tools, default=str))
    except Exception:  # pragma: no cover - defensive
        return len(str(tools))


def _summarize_payload(dropped: list[dict[str, Any]]) -> str:
    """Serialise the dropped prefix for the summarizer prompt, bounded.

    The summarize strategy exists to keep prompts small, so the payload that
    drives it must itself be small: an unbounded
    ``json.dumps(dropped)`` re-sent the entire evicted history (hundreds of KB)
    on every compaction, re-introducing the very timeout the compaction
    guards against.  Truncation is marked so the model knows the note is lossy.
    """
    payload = json.dumps(dropped, default=str)
    if len(payload) > _SUMMARIZE_MAX_CHARS:
        payload = payload[:_SUMMARIZE_MAX_CHARS] + "...[truncated]"
    return payload


def _split_for_compaction(
    messages: list[dict[str, Any]],
    max_messages: int,
    char_budget: int,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """Return ``(dropped_prefix, kept_full)`` or ``(None, None)`` if the list
    fits within the bounds and needs no compaction.

    ``kept_full`` is the *entire* surviving list (system prompt + leading task
    prompt + newest tail) — never just the tail.  The system prompt
    (``messages[0]``) and the leading task prompt (first ``user`` message) are
    always preserved; only the chatty middle/tool history is eligible for
    dropping.  The kept tail never starts with a ``tool`` message (which would
    be an orphan with no owning assistant in the kept list), so the
    chat-template contract is preserved.
    """
    if len(messages) <= max_messages and _total_chars(messages) <= char_budget:
        return None, None
    # ``messages[0]`` is treated as the (preserved) system prompt only when it
    # actually is one; otherwise the whole list is eligible body to trim.
    if messages and messages[0].get("role") == "system":
        head = messages[:1]
        body = list(messages[1:])
    else:
        head = []
        body = list(messages)
    split = 0
    for i, m in enumerate(body):
        if m.get("role") == "user":
            split = i + 1
            break
    fixed = body[:split]
    rest = body[split:]
    remaining_count = max(0, (max_messages - 1) - len(fixed))
    remaining_chars = char_budget - _total_chars(fixed)
    if remaining_chars < 0:
        remaining_chars = 0
    if not rest:
        return None, None
    keep_from = 0
    while keep_from < len(rest):
        tail = rest[keep_from:]
        if len(tail) <= remaining_count and _total_chars(tail) <= remaining_chars:
            break
        keep_from += 1
    # Never start the kept tail on a tool message (orphan guard).
    while keep_from < len(rest) and rest[keep_from].get("role") == "tool":
        keep_from += 1
    # Nothing to drop (or dropping would remove the live tail entirely) — leave
    # the list untouched rather than risk discarding the pending tool_calls.
    if keep_from <= 0 or keep_from >= len(rest):
        return None, None
    kept_full = head + fixed + rest[keep_from:]
    return rest[:keep_from], kept_full


def _compact_messages(
    messages: list[dict[str, Any]],
    max_messages: int,
    char_budget: int,
    summary: str | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Compact *messages* to a bounded working set.

    Preserves the system prompt and the leading task prompt, drops the oldest
    closed tool-exchange prefix, and inserts one stripable ``user`` note that
    summarizes what was dropped.  Returns ``(compacted_list, note)`` where
    *note* is the new note text (or ``None`` when nothing was dropped — i.e.
    the list already fit within ``max_messages`` / ``char_budget``).

    Any compaction note already present in *messages* (from a previous
    compaction in this run, recognised by its LOOP_NOTE_TAG_KEY tag — NOT by
    content prefix, so a real message that merely starts with "CONTEXT NOTE:"
    survives) is replaced rather than stacked, so the note does not grow stale
    and is not double-counted.

    No-refusal guarantee: when a prefix cannot be dropped because the NEWEST
    tail alone exceeds ``char_budget`` (a single giant tool result — the case
    that used to make compaction return the list UNTOUCHED and let the prompt
    grow to 435k tokens), the shrink fallback truncates older contents in
    place instead of doing nothing.
    """
    dropped, kept_full = _split_for_compaction(messages, max_messages, char_budget)
    if dropped is None:
        if len(messages) <= max_messages and _total_chars(messages) <= char_budget:
            # Under both bounds — the common case.  Byte-identical no-op.
            return messages, None
        shrunk, changed = _shrink_to_budget(messages, char_budget)
        if not changed:
            return messages, None
        shrunk = [m for m in shrunk if m.get(LOOP_NOTE_TAG_KEY) != _COMPACT_NOTE_TAG]
        return (
            shrunk
            + [
                {
                    "role": "user",
                    "content": _COMPACT_SHRINK_NOTE,
                    LOOP_NOTE_TAG_KEY: _COMPACT_NOTE_TAG,
                }
            ],
            _COMPACT_SHRINK_NOTE,
        )
    kept_full = [m for m in kept_full if m.get(LOOP_NOTE_TAG_KEY) != _COMPACT_NOTE_TAG]
    stripped = (summary or "").strip()
    summary_clause = f" (working summary: {stripped})" if stripped else ""
    note = _COMPACT_NOTE.format(dropped=len(dropped), summary_clause=summary_clause)
    return (
        kept_full
        + [
            {
                "role": "user",
                "content": note,
                LOOP_NOTE_TAG_KEY: _COMPACT_NOTE_TAG,
            }
        ],
        note,
    )


def _strip_oversized_tool_args(message: dict[str, Any]) -> dict[str, Any]:
    """Return *message* with >500-char tool-call arguments replaced by a
    valid-JSON placeholder.

    Same contract as ``history_compaction._strip_tool_args`` (the gateway
    requires VALID JSON arguments and rejects a half-cut "[truncated]"
    string); a ``write`` call carrying a whole file in its arguments is one
    of the largest things that can sit in the live list.
    """
    tcs = message.get("tool_calls")
    if not tcs or not isinstance(tcs, list):
        return message
    stripped: list[Any] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            stripped.append(tc)
            continue
        func = tc.get("function") or {}
        args = func.get("arguments") or ""
        if isinstance(args, str) and len(args) > 500:
            func = {
                **func,
                "arguments": json.dumps(
                    {"_truncated": True, "_original_len": len(args)}
                ),
            }
            stripped.append({**tc, "function": func})
        else:
            stripped.append(tc)
    return {**message, "tool_calls": stripped}


def _shrink_content(content: Any, keep: int) -> Any:
    """Truncate *content* (str or multimodal list) to roughly *keep* chars."""
    if isinstance(content, str):
        if len(content) <= keep:
            return content
        return (
            content[:keep]
            + f"...[truncated {len(content) - keep} chars to fit context]"
        )
    if isinstance(content, list):
        try:
            kb = len(json.dumps(content, default=str)) // 1024
        except Exception:  # pragma: no cover - defensive
            kb = 0
        return f"[truncated multimodal content ~{kb} KB to fit context]"
    return content


def _trim_message_to_keep(message: dict[str, Any], keep: int) -> dict[str, Any]:
    """Return *message* with its ``content`` truncated to roughly *keep* chars.

    Only the content bytes shrink: role, ids and tool-call pairing keys are
    copied through untouched, so the chat-template contract holds by
    construction.  Returns the same object when there is nothing to trim.
    """
    content = message.get("content")
    if content is None:
        return message
    shrunk = _shrink_content(content, keep)
    if shrunk == content:
        return message
    return {**message, "content": shrunk}


def _shrink_to_budget(
    messages: list[dict[str, Any]],
    char_budget: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Shrink message CONTENTS until ``_total_chars(messages) <= char_budget``.

    The no-refusal fallback behind :func:`_compact_messages`: when dropping a
    closed prefix cannot help (the newest tail alone is over budget), reduce
    the bytes of older eligible messages instead of leaving the list
    untouched.  Guarantees:

    * nothing is ever DROPPED — same message count, same roles, same
      ``tool_call_id``s, so the chat-template pairing contract holds by
      construction;
    * older oversized messages are stubbed first, oldest-first; oversized
      tool-call arguments are replaced with a valid-JSON placeholder;
    * the leading system prompt and the leading task-prompt user message are
      preserved in full unless every other move has been spent — only then
      (Phase 3) are their contents truncated to ``_SHRINK_HEAD_KEEP``, marked,
      so an over-budget task prompt degrades gracefully instead of killing
      the run.

    Returns ``(messages, changed)``.  Raises ``RuntimeError`` only when even
    the fully-shrunk list cannot fit (an absurd budget smaller than the
    per-message keep size) — a clear failure instead of a guaranteed HTTP 400.
    """
    msgs = list(messages)
    if _total_chars(msgs) <= char_budget:
        return msgs, False
    start = 1 if msgs and msgs[0].get("role") == "system" else 0
    head, body = msgs[:start], msgs[start:]
    first_user = next((i for i, m in enumerate(body) if m.get("role") == "user"), None)
    last_assistant = next(
        (i for i in range(len(body) - 1, -1, -1) if body[i].get("role") == "assistant"),
        None,
    )
    newest_start = last_assistant if last_assistant is not None else len(body)
    changed = False

    def _total() -> int:
        return _total_chars(head) + _total_chars(body)

    # Phase 1: older eligible messages, oldest first.  Args first (cheap,
    # keeps identifying info), then stub contents of still-oversized ones.
    for i in range(len(body)):
        if _total() <= char_budget:
            return head + body, changed
        if i == first_user or i >= newest_start:
            continue
        if _message_size(body[i]) <= _SHRINK_MIN_CHARS:
            continue
        stripped = _strip_oversized_tool_args(body[i])
        content = stripped.get("content")
        if isinstance(content, str) and len(content) > _SHRINK_MIN_CHARS:
            kb = max(1, len(content) // 1024)
            stripped = {
                **stripped,
                "content": (
                    f"[truncated {kb} KB message — dropped to fit context; "
                    "re-run the tool if needed]"
                ),
            }
        elif content is not None and not isinstance(content, str):
            stripped = {**stripped, "content": _shrink_content(content, 0)}
        if stripped != body[i]:
            body[i] = stripped
            changed = True

    # Phase 2 (last resort): the newest exchange itself — truncate contents
    # (never drop), strip oversized args.
    for i in range(newest_start, len(body)):
        if _total() <= char_budget:
            return head + body, changed
        stripped = _strip_oversized_tool_args(body[i])
        content = stripped.get("content")
        if content is not None:
            stripped = {
                **stripped,
                "content": _shrink_content(content, _SHRINK_NEWEST_KEEP),
            }
        if stripped != body[i]:
            body[i] = stripped
            changed = True

    # Phase 3 (final resort): the FIXED part — leading system prompt and the
    # leading task-prompt user message.  Truncate their contents to a bounded
    # keep size (roles/ids untouched, nothing dropped).  Before this phase a
    # fat task prompt was an instant hard failure that killed the whole
    # autonomous run; now it degrades to a marked summary instead.
    for i in range(len(head)):
        if _total() <= char_budget:
            return head + body, changed
        trimmed = _trim_message_to_keep(head[i], _SHRINK_HEAD_KEEP)
        if trimmed != head[i]:
            head[i] = trimmed
            changed = True
    if first_user is not None and first_user < len(body):
        if _total() <= char_budget:
            return head + body, changed
        trimmed = _trim_message_to_keep(body[first_user], _SHRINK_HEAD_KEEP)
        if trimmed != body[first_user]:
            body[first_user] = trimmed
            changed = True

    if _total() > char_budget:
        raise RuntimeError(
            f"prompt cannot fit the context budget of {char_budget} chars "
            f"even after shrinking (system prompt + task prompt + newest "
            f"exchange alone are over it)"
        )
    return head + body, changed
