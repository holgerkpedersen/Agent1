"""Regression tests for the warn-once seam helpers in the monitoring layer.

The monitoring dashboard fail-opens on several optional seams (metrics refresh
hook, ``git log`` panel, wiki stats, reasoning/token capture).  Returning an
empty value must not 500 a poll, but it must not be SILENT either: "nothing to
show" and "this seam is broken" were byte-identical, which is exactly how the
dead metric references fixed in ``harnessfix.scoring`` survived for months.

These tests pin the two halves of the contract that make a warning usable on a
polled surface:

1. a broken seam WARNS (with traceback), so a defect is visible at all;
2. it does not flood — one persistent failure logs once, while a genuinely new
   failure and a failure after recovery are still reported.
"""

from __future__ import annotations

import logging

import pytest

from agent_core.monitoring import seams


@pytest.fixture(autouse=True)
def _clean_latches():
    """The latch registry is module state; never leak it between tests."""
    seams.reset()
    yield
    seams.reset()


def test_warn_once_logs_warning_with_traceback(caplog) -> None:
    """A swallowed seam failure must produce a WARNING with ``exc_info``."""
    log = logging.getLogger("agent_core.monitoring.test-seams")
    err = RuntimeError("seam is broken")

    with caplog.at_level(logging.WARNING):
        seams.warn_once(log, "refresh", "metrics refresh hook failed", err)

    assert [r.levelname for r in caplog.records] == ["WARNING"]
    record = caplog.records[0]
    message = record.getMessage()
    assert "metrics refresh hook failed" in message
    # The failure detail is in the line, so the defect is diagnosable.
    assert "RuntimeError: seam is broken" in message
    # The traceback is attached, not just a bare string.
    assert record.exc_info is not None


def test_warn_once_deduplicates_a_persistent_failure(caplog) -> None:
    """A polled seam that stays broken must log ONCE, not per request."""
    log = logging.getLogger("agent_core.monitoring.test-seams")
    err = RuntimeError("seam is broken")

    with caplog.at_level(logging.WARNING):
        for _ in range(50):
            seams.warn_once(log, "refresh", "metrics refresh hook failed", err)

    assert len(caplog.records) == 1


def test_warn_once_reports_a_distinct_failure_for_the_same_key(caplog) -> None:
    """A seam failing in a NEW way is not hidden by the previous latch entry."""
    log = logging.getLogger("agent_core.monitoring.test-seams")

    with caplog.at_level(logging.WARNING):
        seams.warn_once(log, "wiki", "wiki stats unavailable", ValueError("bad json"))
        seams.warn_once(log, "wiki", "wiki stats unavailable", ValueError("bad json"))
        seams.warn_once(log, "wiki", "wiki stats unavailable", OSError("gone"))

    assert len(caplog.records) == 2
    assert "ValueError" in caplog.records[0].getMessage()
    assert "OSError" in caplog.records[1].getMessage()


def test_seam_ok_clears_the_latch_so_a_relapse_warns_again(caplog) -> None:
    """A seam that recovers and breaks again must be reported again."""
    log = logging.getLogger("agent_core.monitoring.test-seams")
    err = RuntimeError("seam is broken")

    with caplog.at_level(logging.WARNING):
        seams.warn_once(log, "git-log", "git log unavailable", err)
        seams.seam_ok("git-log")  # it worked once
        seams.warn_once(log, "git-log", "git log unavailable", err)

    assert len(caplog.records) == 2


def test_distinct_keys_do_not_suppress_each_other(caplog) -> None:
    """Each seam has its own latch: one broken seam cannot mute another."""
    log = logging.getLogger("agent_core.monitoring.test-seams")
    err = RuntimeError("boom")

    with caplog.at_level(logging.WARNING):
        seams.warn_once(log, "refresh", "refresh failed", err)
        seams.warn_once(log, "wiki", "wiki failed", err)

    assert len(caplog.records) == 2


# --------------------------------------------------------------------------
# The REAL seams: the handler must warn, and must keep its fail-open contract.
# --------------------------------------------------------------------------


def _bare_handler(monkeypatch, base_dir):
    """A handler built without a live socket, as the existing API tests do."""
    from agent_core.monitoring.dashboard_api import DashboardAPIHandler

    handler = DashboardAPIHandler.__new__(DashboardAPIHandler)
    monkeypatch.setattr(type(handler), "_base_dir", str(base_dir), raising=False)
    handler._base_dir = str(base_dir)
    return handler


def test_refresh_hook_failure_warns_and_request_still_succeeds(
    monkeypatch, tmp_path, caplog
) -> None:
    """A broken refresh hook must WARN, not vanish behind ``pass``.

    This is the seam with the worst failure mode: the hook is what pulls
    cross-process metric events into the collector, so swallowing its
    exception means every panel serves stale data with no trace anywhere.
    The fail-open contract must survive: the hook still never raises.
    """
    from agent_core.monitoring.dashboard_api import DashboardAPIHandler

    handler = _bare_handler(monkeypatch, tmp_path)
    calls: list[int] = []

    def _broken(collector):
        calls.append(1)
        raise RuntimeError("bridge is dead")

    monkeypatch.setattr(type(handler), "_refresh", staticmethod(_broken))
    handler._collector = object()  # any non-None collector

    with caplog.at_level(logging.WARNING):
        handler._maybe_refresh()  # must NOT raise
        handler._maybe_refresh()  # polled: still must not raise
        handler._maybe_refresh()

    # Fail-open: the hook ran every time and never propagated.
    assert len(calls) == 3
    # Visible, but once — not once per poll.
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "refresh hook failed" in message
    assert "stale" in message
    assert "RuntimeError: bridge is dead" in message
    assert warnings[0].exc_info is not None
    assert DashboardAPIHandler is not None


def test_refresh_hook_success_after_failure_warns_again(
    monkeypatch, tmp_path, caplog
) -> None:
    """A seam that recovers and breaks again must be reported again."""
    handler = _bare_handler(monkeypatch, tmp_path)
    state = {"broken": True}

    def _hook(collector):
        if state["broken"]:
            raise RuntimeError("bridge is dead")

    monkeypatch.setattr(type(handler), "_refresh", staticmethod(_hook))
    handler._collector = object()

    with caplog.at_level(logging.WARNING):
        handler._maybe_refresh()  # warns
        state["broken"] = False
        handler._maybe_refresh()  # recovers -> latch cleared
        state["broken"] = True
        handler._maybe_refresh()  # warns again

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2


def test_autonomous_status_git_failure_warns_and_degrades(
    monkeypatch, tmp_path, caplog
) -> None:
    """A dead ``git log`` must warn, and still return a usable payload."""
    import agent_core.monitoring.dashboard_api as api_mod

    handler = _bare_handler(monkeypatch, tmp_path)

    def _boom(*args, **kwargs):
        raise FileNotFoundError("git is not installed")

    monkeypatch.setattr(api_mod.subprocess, "run", _boom)

    with caplog.at_level(logging.WARNING):
        data = handler._autonomous_status()

    # Fail-open: the endpoint still answers with a full payload.
    assert data["recent_commits"] == []
    assert "status" in data and "history" in data
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("git log unavailable" in m for m in messages)
    assert any("FileNotFoundError" in m for m in messages)


class _StreamFakeAgent:
    """Minimal ``Agent`` for the streaming transport: one turn, one answer."""

    model_name = "fake/stream-agent"

    def __init__(self) -> None:
        self.turns: list[str] = []
        self._last_turn_answer = ""
        self._last_turn_error = None

    async def chat_nlp(self, user_input, images=None):
        self.turns.append(user_input)
        self._last_turn_answer = "the MODEL answered /help itself"

    def clear_history(self) -> None:
        pass


def test_stream_slash_failure_warns_instead_of_falling_through(
    monkeypatch, caplog
) -> None:
    """A BROKEN offline-slash path must warn, not masquerade as a plain message.

    ``AgentTurnRunner.stream`` uses ``offline = None`` to mean "this is not an
    offline command", so a failing ``run_slash`` produced the SAME value: the
    slash text fell through to the model, which invents an answer — exactly the
    failure the offline path exists to prevent. Fail-open is kept (the turn
    still runs), but the two cases must be distinguishable in the log.
    """
    import agent_core.commands.slash as slash_mod
    from agent_core.monitoring.chat_api import AgentTurnRunner

    def _boom(agent, message):
        raise RuntimeError("slash registry is broken")

    monkeypatch.setattr(slash_mod, "run_slash", _boom)

    agent = _StreamFakeAgent()
    with caplog.at_level(logging.WARNING):
        events = list(AgentTurnRunner(agent=agent).stream("/help"))
        events = list(AgentTurnRunner(agent=agent).stream("/help"))

    # Fail-open: the request is served, the turn reaches the model.
    assert events, "the stream must still emit events"
    assert agent.turns == ["/help", "/help"]

    # Visible, and only once: this seam runs per message, so a persistent
    # defect must not emit a line per chat message.
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "offline slash resolution failed" in message
    assert "falling back to the model" in message
    assert "RuntimeError: slash registry is broken" in message
    assert warnings[0].exc_info is not None


def test_stream_slash_success_clears_the_latch(monkeypatch, caplog) -> None:
    """A recovering offline path must re-arm the warning for a later failure."""
    import agent_core.commands.slash as slash_mod
    from agent_core.monitoring.chat_api import AgentTurnRunner

    state = {"broken": True}

    def _flaky(agent, message):
        if state["broken"]:
            raise RuntimeError("slash registry is broken")
        return None  # a working seam that simply is not an offline command

    monkeypatch.setattr(slash_mod, "run_slash", _flaky)

    agent = _StreamFakeAgent()
    with caplog.at_level(logging.WARNING):
        list(AgentTurnRunner(agent=agent).stream("/help"))  # warns
        state["broken"] = False
        list(AgentTurnRunner(agent=agent).stream("/help"))  # recovers
        state["broken"] = True
        list(AgentTurnRunner(agent=agent).stream("/help"))  # warns again

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
