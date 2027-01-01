"""Regression tests for the retry-permission gate (card ebf9defa…, arXiv 2610.15884).

Two places in this workspace retried a call without recording WHY the repeat
was safe:

* ``Agent.chat_nlp`` replayed a whole turn from a history snapshot after a
  transient connection failure.  Nothing checked whether the failed attempt had
  already written files — replaying repeats those writes (a duplicated effect).
* ``harnessfix.kanban_bridge._record_failure`` re-queued a failed inbound
  message on the bare fact that a handler returned False, and retried an
  unknown op with no declared effect class at all.

These tests pin the gate: a retry needs evidence of non-execution, and the
justification is recorded.
"""

from __future__ import annotations

import asyncio

import agent as agent_mod
from agent import Agent
from agent_core.bootstrap import AgentDisplayMode


def _patch_agent(monkeypatch, bot, fake_loop):
    """Make chat_nlp testable: silence UI, no real sleep, capture finish."""
    captured = {}

    def fake_finish(final_text=None, llm_error=None, loop=None, display_mode=None):
        captured["text"] = final_text
        captured["err"] = llm_error

    monkeypatch.setattr(bot, "_run_chained_tool_loop", fake_loop)
    monkeypatch.setattr(bot, "_finish_turn", fake_finish)
    monkeypatch.setattr(bot, "_refresh_system_message", lambda *a, **k: None)
    monkeypatch.setattr(bot, "_append_user_turn", lambda *a, **k: None)
    monkeypatch.setattr(
        agent_mod, "_resolve_display_mode", lambda: AgentDisplayMode.QUIET
    )

    async def _no_sleep(*a, **k):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    return captured


def test_turn_is_retried_when_nothing_was_executed(monkeypatch) -> None:
    """No mutation marker → provably not executed → retry is permitted."""
    bot = Agent(workspace=".")
    bot._chat_history = []
    calls = {"n": 0}
    loop_token = object()

    async def fake_loop(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return ("", [], "[Error: read timed out]", loop_token)
        return ("Done", [{"role": "assistant", "content": "Done"}], None, loop_token)

    captured = _patch_agent(monkeypatch, bot, fake_loop)
    asyncio.run(bot.chat_nlp("do it"))

    assert calls["n"] == 2, "a clean attempt must still be retried"
    assert captured["err"] is None
    ledger = bot._last_retry_ledger
    assert ledger.allowed_entries(), "the permitted retry must be recorded"


def test_turn_is_not_replayed_after_a_write(monkeypatch) -> None:
    """A mutated attempt must NOT be replayed from the snapshot."""
    bot = Agent(workspace=".")
    calls = {"n": 0}
    loop_token = object()

    async def fake_loop(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # The attempt got as far as writing a file before the connection
            # died — exactly the case a blind replay would duplicate.
            bot._chat_history.append(
                {
                    "role": "tool",
                    "content": "Written C:/tmp/x.py\n[verify] py_compile ✓",
                }
            )
        return ("", [], "[Error: read timed out]", loop_token)

    captured = _patch_agent(monkeypatch, bot, fake_loop)
    asyncio.run(bot.chat_nlp("do it"))

    assert calls["n"] == 1, "replaying would repeat the write"
    assert captured["err"] is not None
    ledger = bot._last_retry_ledger
    assert not ledger.allowed_entries(), "the refused retry must be recorded as refused"


def test_bridge_requeue_records_retry_permission(tmp_path, monkeypatch) -> None:
    """The bridge's retry of a known op carries an explicit permission."""
    import harnessfix.kanban_bridge as kb

    monkeypatch.setattr(kb, "DEAD_LETTER_DIR", tmp_path / "dead-letter")
    qdir = tmp_path / "q"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "messages.jsonl").write_text(
        '{"seq": 1, "op": "card_create", "source_id": "s1"}\n', encoding="utf-8"
    )
    monkeypatch.setattr(kb, "_process_single_message", lambda msg: False)

    assert kb.process_inbound(qdir) == 0

    lines = (qdir / "messages.jsonl").read_text(encoding="utf-8").splitlines()
    requeued = [__import__("json").loads(x) for x in lines][-1]
    assert "[retry] permission" in requeued["_retry_permission"]


def test_bridge_unknown_op_gets_no_permission(tmp_path, monkeypatch) -> None:
    """An op with no declared effect class is never granted a permission."""
    import harnessfix.kanban_bridge as kb

    monkeypatch.setattr(kb, "DEAD_LETTER_DIR", tmp_path / "dead-letter")
    qdir = tmp_path / "q"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "messages.jsonl").write_text(
        '{"seq": 1, "op": "totally_unknown_op", "source_id": "s2"}\n', encoding="utf-8"
    )
    monkeypatch.setattr(kb, "_process_single_message", lambda msg: False)

    kb.process_inbound(qdir)

    lines = (qdir / "messages.jsonl").read_text(encoding="utf-8").splitlines()
    requeued = [__import__("json").loads(x) for x in lines][-1]
    assert "refused" in requeued["_retry_permission"]
