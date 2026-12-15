"""Regression: the REPL has ONE shutdown sequence, used by every exit path.

The loop has three ways out — Ctrl+C / stdin end at the prompt
(``user_input is None``), the ``quit``/``exit``/``q`` keyword, and EOF — and
each one used to repeat the same five calls inline.  Adding a step to one
exit therefore silently skipped the others.

These tests pin the contract against the REAL ``_shutdown`` helper:
state is persisted, the uncommitted reminder runs, and it runs LAST (a save
must never be lost behind the git check).
"""

from __future__ import annotations

import inspect

import pytest

import agent
from agent_core.cli import interactive


class _Recorder:
    """Records call order across the shutdown helpers."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def record(self, name: str):
        def _fn(*_args, **_kwargs):
            self.calls.append(name)

        return _fn


@pytest.fixture()
def shutdown_calls(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """Stub every helper ``_shutdown`` calls, keeping their order visible."""
    rec = _Recorder()
    bot = agent.Agent(workspace=".")
    monkeypatch.setattr(interactive, "_persist_session_state", rec.record("persist"))
    monkeypatch.setattr(
        agent.Agent, "_save_memory", rec.record("save_memory"), raising=False
    )
    monkeypatch.setattr(
        interactive, "save_meta_policy_weights", rec.record("meta_policy")
    )
    monkeypatch.setattr(interactive, "_save_line_history", rec.record("line_history"))
    monkeypatch.setattr(interactive, "_warn_uncommitted", rec.record("warn_git"))
    return bot, rec


def test_shutdown_runs_every_step_in_order(shutdown_calls) -> None:
    """All five persistence steps run, once each, with the git warning last."""
    bot, rec = shutdown_calls

    interactive._shutdown(bot)

    assert rec.calls == [
        "persist",
        "save_memory",
        "meta_policy",
        "line_history",
        "warn_git",
    ]


def test_every_exit_path_delegates_to_shutdown() -> None:
    """No exit path may re-inline the sequence (it would drift)."""
    source = inspect.getsource(interactive.run_interactive)

    # Three exits: prompt EOF (None), quit keyword, stdin EOF exception.
    assert source.count("_shutdown(agent)") == 3, "expected 3 exit paths"

    # The steps must live only inside _shutdown, never inline in the loop.
    for step in (
        "_persist_session_state(",
        "save_meta_policy_weights(",
        "_save_line_history(",
        "_warn_uncommitted(",
    ):
        assert step not in source, f"{step} is inlined in the REPL loop again"


def test_shutdown_is_the_only_caller_of_persist_session_state() -> None:
    """_persist_session_state stays reachable through _shutdown only."""
    src = inspect.getsource(interactive)
    helper = inspect.getsource(interactive._shutdown)

    assert "_persist_session_state(agent)" in helper
    # One definition + one call site inside _shutdown.
    assert src.count("_persist_session_state(agent)") == 1
