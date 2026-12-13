"""Observation-aware compaction: tool results survive the trim as stubs.

``_trim_chat_history`` used to enforce ``_HISTORY_CHAR_BUDGET`` by DELETING
the oldest messages outright, so the record of what the agent actually
observed (a ``read``'s file content, a ``search``'s hits, a ``run``'s output)
disappeared completely; only a one-line note said "messages were dropped".
This module pins the ACON-style behaviour that replaced it: a dropped ``tool``
result is replaced by a compact stub carrying the tool NAME, the original
size, and head/tail slices, appended to the compaction note.

The stubs must also stay out of the way of the pins that already read the
note: ``_compaction_note_goal`` splits on ``Original task (do not lose sight
of it): `` and takes everything AFTER it, so the goal excerpt has to remain
the LAST line of the note.
"""

from __future__ import annotations

import pytest

from agent_core.history_compaction import (
    _compaction_note_goal,
    _HISTORY_CHAR_BUDGET,
    _MAX_CHAT_MESSAGES,
    _OBSERVATION_STUB_HEADER,
    _observation_stubs,
    _tool_call_name_index,
    _trim_chat_history,
)

GOAL = "Improve the REPL compaction path."

BIG_RESULT = "FILE-LINE\n" * 400  # 4000 chars — well over the stub head+tail


def _tool_exchange(
    call_id: str,
    name: str,
    result: str,
    args: str = '{"path": "agent_core/agent.py"}',
) -> list[dict[str, object]]:
    """An assistant tool_calls message plus its tool result."""
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def _overflow_history(*, tool_first: bool = True) -> list[dict[str, object]]:
    """A history that MUST trim: a big tool result early, a giant user later."""
    messages: list[dict[str, object]] = [{"role": "system", "content": "SYS"}]
    messages.append({"role": "user", "content": "read the file"})
    if tool_first:
        messages += _tool_exchange("call_read_1", "read", BIG_RESULT)
    messages.append({"role": "assistant", "content": "read it."})
    # One message bigger than the whole budget, placed last-but-one so the
    # trim has to cut everything before it.
    messages.append({"role": "user", "content": "x" * (_HISTORY_CHAR_BUDGET + 500)})
    messages.append({"role": "assistant", "content": "kort svar"})
    return messages


def _notes(messages: list[dict[str, object]]) -> list[str]:
    return [
        str(m.get("content") or "")
        for m in messages
        if str(m.get("content") or "").startswith("[context compaction]")
    ]


class TestToolCallNameIndex:
    def test_maps_call_id_to_tool_name(self) -> None:
        messages = _tool_exchange("call_9", "search", "hit")
        assert _tool_call_name_index(messages) == {"call_9": "search"}

    def test_unknown_call_id_maps_to_nothing(self) -> None:
        assert _tool_call_name_index([{"role": "user", "content": "hi"}]) == {}

    def test_malformed_tool_calls_are_ignored(self) -> None:
        messages = [
            {"role": "assistant", "tool_calls": ["not-a-dict", {"id": None}]},
        ]
        assert _tool_call_name_index(messages) == {}


class TestObservationStubs:
    def test_big_result_is_replaced_by_head_and_tail(self) -> None:
        messages = _tool_exchange("c1", "read", BIG_RESULT)
        stubs = _observation_stubs(messages, _tool_call_name_index(messages))
        assert len(stubs) == 1
        content = str(stubs[0]["content"])
        assert "elided by compaction" in content
        assert "read" in content  # the tool NAME survives
        assert str(len(BIG_RESULT)) in content  # original size survives
        assert "FILE-LINE" in content  # head survives
        # Far smaller than the original, but not empty.
        assert len(content) < len(BIG_RESULT) // 3
        # The call id is preserved, so the stub still answers its call.
        assert stubs[0]["tool_call_id"] == "c1"
        assert stubs[0]["role"] == "tool"

    def test_small_result_is_not_stubbed(self) -> None:
        messages = _tool_exchange("c2", "read", "tiny")
        assert _observation_stubs(messages, {}) == []

    def test_no_tool_messages_yields_no_stubs(self) -> None:
        assert _observation_stubs([{"role": "user", "content": "x" * 9000}], {}) == []

    def test_stub_cap_bounds_the_note_size(self) -> None:
        messages: list[dict[str, object]] = []
        for i in range(40):
            messages += _tool_exchange(f"c{i}", "run", "y" * 5000)
        stubs = _observation_stubs(messages, _tool_call_name_index(messages))
        total = sum(len(str(s.get("content") or "")) for s in stubs)
        assert len(stubs) <= 12
        assert total <= 2000

    def test_unnamed_result_still_gets_a_stub(self) -> None:
        """A result whose call is gone from the window must not lose its stub."""
        messages = [{"role": "tool", "tool_call_id": "gone", "content": "z" * 5000}]
        stubs = _observation_stubs(messages, {})
        assert len(stubs) == 1
        assert "tool returned 5000 chars" in str(stubs[0]["content"])


class TestTrimCarriesObservationStubs:
    def test_dropped_tool_result_leaves_a_stub_in_the_note(self) -> None:
        trimmed = _trim_chat_history(_overflow_history(), GOAL)
        notes = _notes(trimmed)
        assert notes, "no compaction note was emitted"
        note = notes[0]
        assert _OBSERVATION_STUB_HEADER.strip() in note
        assert "elided by compaction" in note
        assert "read" in note

    def test_goal_excerpt_stays_last_and_survives_the_stubs(self) -> None:
        """The stubs must not break the (note, goal) contract other code reads."""
        trimmed = _trim_chat_history(_overflow_history(), GOAL)
        note = _notes(trimmed)[0]
        assert _compaction_note_goal(note) == GOAL
        # The goal line is the LAST line, so nothing after it can confuse the
        # split that recovers it.
        assert note.splitlines()[-1].startswith("Original task")

    def test_trim_without_tool_results_has_no_stub_block(self) -> None:
        messages: list[dict[str, object]] = [{"role": "system", "content": "SYS"}]
        messages.append({"role": "user", "content": "x" * (_HISTORY_CHAR_BUDGET + 500)})
        messages.append({"role": "assistant", "content": "kort svar"})
        trimmed = _trim_chat_history(messages, GOAL)
        note = _notes(trimmed)[0]
        assert _OBSERVATION_STUB_HEADER.strip() not in note
        assert _compaction_note_goal(note) == GOAL

    def test_trimmed_history_still_fits_the_budget(self) -> None:
        """The stubs must not resurrect the pressure the trim just relieved."""
        trimmed = _trim_chat_history(_overflow_history(), GOAL)
        body_size = sum(
            len(str(m.get("content") or "")) for m in trimmed[1:]
        )
        assert body_size <= _HISTORY_CHAR_BUDGET

    def test_trim_is_idempotent_on_an_already_trimmed_history(self) -> None:
        once = _trim_chat_history(_overflow_history(), GOAL)
        twice = _trim_chat_history([dict(m) for m in once], GOAL)
        assert [m.get("role") for m in twice] == [m.get("role") for m in once]

    def test_note_is_still_a_user_message(self) -> None:
        trimmed = _trim_chat_history(_overflow_history(), GOAL)
        notes = [
            m
            for m in trimmed
            if str(m.get("content") or "").startswith("[context")
        ]
        assert notes and notes[0]["role"] == "user"

    def test_tool_results_that_survive_are_untouched(self) -> None:
        """Only DROPPED results are stubbed; the kept tail stays verbatim."""
        messages: list[dict[str, object]] = [{"role": "system", "content": "SYS"}]
        messages.append({"role": "user", "content": "x" * (_HISTORY_CHAR_BUDGET + 500)})
        messages.append({"role": "assistant", "content": "ok"})
        messages += _tool_exchange("keep_me", "search", "KEEP THIS RESULT")
        trimmed = _trim_chat_history(messages, GOAL)
        kept = [m for m in trimmed if m.get("role") == "tool"]
        assert kept, "the newest tool result should have survived"
        assert kept[0]["content"] == "KEEP THIS RESULT"


class TestCountCapAlsoStubs:
    """The COUNT cap is the most common trim path and must stub too.

    The count cap removes a prefix of the history BEFORE the char walk runs,
    so those messages are not in ``body`` at all.  Stubs used to be built from
    the char-budget drop only, which meant a tool result pushed out by the
    message count vanished silently — the exact symptom the stub feature
    exists to fix.
    """

    def _count_overflow(self) -> list[dict[str, object]]:
        """A history whose ONLY pressure is the message count.

        Every message is small, so the char budget is never reached; only
        ``_MAX_CHAT_MESSAGES`` can trigger the trim.  The big tool result sits
        at the very start so the count cap is what drops it.
        """
        messages: list[dict[str, object]] = [{"role": "system", "content": "SYS"}]
        messages += _tool_exchange("call_early", "run", BIG_RESULT)
        for i in range(_MAX_CHAT_MESSAGES + 5):
            messages.append({"role": "user", "content": f"turn {i}"})
            messages.append({"role": "assistant", "content": f"ok {i}"})
        return messages

    def test_count_cap_emits_a_stub_for_dropped_tool_result(self) -> None:
        trimmed = _trim_chat_history(self._count_overflow(), GOAL)
        # Sanity: the count cap really is what fired — no tool result left.
        assert not [m for m in trimmed if m.get("role") == "tool"]
        note = _notes(trimmed)[0]
        assert _OBSERVATION_STUB_HEADER.strip() in note
        assert "elided by compaction" in note

    def test_count_cap_stub_keeps_the_tool_name(self) -> None:
        """The naming call is dropped too, so the index must be built from all."""
        trimmed = _trim_chat_history(self._count_overflow(), GOAL)
        note = _notes(trimmed)[0]
        assert "run returned" in note

    def test_count_cap_note_still_fits_the_count_cap(self) -> None:
        from agent_core.history_compaction import _MAX_CHAT_MESSAGES

        trimmed = _trim_chat_history(self._count_overflow(), GOAL)
        assert len(trimmed) <= _MAX_CHAT_MESSAGES
        assert trimmed[0]["role"] == "system"

    def test_count_cap_goal_is_still_recoverable(self) -> None:
        trimmed = _trim_chat_history(self._count_overflow(), GOAL)
        assert _compaction_note_goal(_notes(trimmed)[0]) == GOAL


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
