"""Tests for the mid-run steering queue and its injection into tool loops.

Covers the three layers of the feature:

* :class:`agent_core.steering.SteeringQueue` — FIFO, caps, drain semantics.
* :meth:`agent_core.agent.AgentCore.steering_queue` — one shared inbox per agent.
* :class:`agent_core.llm.tool_loop.ToolLoopRunner` — pending steering is drained
  at a safe checkpoint and reaches the model BEFORE its next decision; an
  absent queue changes nothing (backward compatibility).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent_core.agent import Agent
from agent_core.llm.tool_loop import ToolLoopRunner
from agent_core.steering import SteeringQueue


# ---------------------------------------------------------------------------
#  SteeringQueue
# ---------------------------------------------------------------------------
def test_push_and_drain_preserves_fifo_order() -> None:
    queue = SteeringQueue()
    assert queue.push("first") is True
    assert queue.push("second") is True
    assert queue.pending() == 2
    assert queue.drain() == ["first", "second"]
    assert queue.pending() == 0
    # Drain is consume-once: a second drain delivers nothing.
    assert queue.drain() == []


def test_blank_messages_are_rejected() -> None:
    queue = SteeringQueue()
    assert queue.push("   ") is False
    assert queue.push("") is False
    assert queue.pending() == 0


def test_long_message_is_truncated_to_cap() -> None:
    queue = SteeringQueue(max_message_len=10)
    queue.push("a" * 50)
    assert len(queue.drain()[0]) == 10


def test_full_queue_drops_newest_and_counts() -> None:
    queue = SteeringQueue(max_queue_size=2)
    assert queue.push("one") is True
    assert queue.push("two") is True
    assert queue.push("three") is False
    # Older guidance is never evicted by a newer message.
    assert queue.drain() == ["one", "two"]
    assert queue.dropped_count == 1


def test_clear_discards_pending() -> None:
    queue = SteeringQueue()
    queue.push("x")
    queue.clear()
    assert queue.pending() == 0


def test_invalid_caps_are_rejected() -> None:
    with pytest.raises(ValueError):
        SteeringQueue(max_message_len=0)
    with pytest.raises(ValueError):
        SteeringQueue(max_queue_size=0)


# ---------------------------------------------------------------------------
#  Agent wiring
# ---------------------------------------------------------------------------
def test_agent_steering_queue_is_shared(tmp_path: Any) -> None:
    agent = Agent(workspace=str(tmp_path))
    first = agent.steering_queue()
    assert isinstance(first, SteeringQueue)
    # The REPL pushes from the input path and the loop drains it; both must
    # see the SAME inbox, not two queues.
    assert agent.steering_queue() is first


# ---------------------------------------------------------------------------
#  Tool-loop injection
# ---------------------------------------------------------------------------
def _run_loop(
    steering: SteeringQueue | None,
) -> tuple[str, list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Run a loop where the user steers mid-tool.

    Returns ``(final_text, final_messages, per_call_message_snapshots)``.
    ``llm_chat_fn`` follows the REAL contract — it returns
    ``(text, updated_messages)`` and appends its own assistant message — so
    this exercises the same shape production callers use.
    """
    calls = {"n": 0}
    snapshots: list[list[dict[str, Any]]] = []

    async def fake_llm(
        messages: list, tools: Any = None, **kwargs: Any
    ) -> tuple[str, list]:
        snapshots.append([dict(m) for m in messages])
        calls["n"] += 1
        updated = list(messages)
        if calls["n"] == 1:
            updated.append(
                {
                    "role": "assistant",
                    "content": "working",
                    "tool_calls": [
                        {"id": "t1", "name": "read_file", "args": {"path": "a.py"}}
                    ],
                }
            )
            return "working", updated
        updated.append({"role": "assistant", "content": "done"})
        return "done", updated

    async def fake_exec(name: str, args: dict) -> str:
        # The user types steering text WHILE this tool is running.
        if steering is not None:
            steering.push("use the fast path")
        return "ok"

    runner = ToolLoopRunner(steering_queue=steering)
    text, messages = asyncio.run(
        runner.run([{"role": "user", "content": "go"}], fake_llm, fake_exec)
    )
    return text, messages, snapshots


def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
    return [str(m.get("content", "")) for m in messages if m.get("role") == "user"]


def test_steering_reaches_the_model_on_the_next_call() -> None:
    queue = SteeringQueue()
    text, _messages, snapshots = _run_loop(queue)
    assert text == "done"
    # Call 1 saw only the request; call 2 must see the request PLUS the
    # steering note — proof it landed before the model's next decision.
    assert len(_user_texts(snapshots[0])) == 1
    second = _user_texts(snapshots[1])
    assert len(second) == 2
    assert "use the fast path" in second[1]


def test_steering_note_survives_in_persisted_history() -> None:
    """Steering is real user words, not a loop guard note: it must PERSIST so
    the model still sees it on the next turn (see _drain_steering's contract)."""
    queue = SteeringQueue()
    _text, messages, _snapshots = _run_loop(queue)
    notes = [m for m in messages if "use the fast path" in str(m.get("content", ""))]
    assert len(notes) == 1
    assert notes[0]["role"] == "user"


def test_loop_without_queue_is_unchanged() -> None:
    text, _messages, snapshots = _run_loop(None)
    assert text == "done"
    # No queue: nothing is injected — every LLM call sees only the request.
    for snapshot in snapshots:
        assert len(_user_texts(snapshot)) == 1
