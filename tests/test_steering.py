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
import json
import threading
from contextlib import contextmanager
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any

import pytest

from agent_core.agent import Agent
from agent_core.llm.tool_loop import ToolLoopRunner
from agent_core.monitoring.dashboard_api import DashboardAPIHandler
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


# ── dashboard surface: POST /api/steering is the input half ───────────────


class _StubService:
    """Chat service stub exposing the same agent resolver the real one has."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    def _resolve_agent(self) -> Any:
        return self._agent


@contextmanager
def _stubbed_chat_service(agent: Any):
    """Install a chat service on the handler class, restoring it afterwards.

    ``_chat`` is assigned on ``DashboardAPIHandler`` itself: the handler reads
    it through :meth:`DashboardAPIHandler._chat_service`, which looks the
    attribute up on the class that DEFINES it - an assignment on a subclass
    would be invisible there.  The restore matters: pytest runs tests in one
    process, and a leaked stub would hand a dead agent to unrelated tests.
    """
    original = DashboardAPIHandler._chat
    DashboardAPIHandler._chat = _StubService(agent)
    try:
        yield
    finally:
        DashboardAPIHandler._chat = original


def _quiet_handler_class() -> type:
    class Handler(DashboardAPIHandler):
        def log_message(self, *args: Any) -> None:  # keep test output quiet
            pass

    return Handler


def _post_steering(handler_cls, body: dict, origin: str | None = "http://localhost"):
    httpd = ThreadingHTTPServer(("localhost", 0), handler_cls)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://localhost:{httpd.server_address[1]}/api/steering"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Origin": origin} if origin else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status, payload = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        status, payload = exc.code, {}
    finally:
        httpd.shutdown()
        httpd.server_close()
    return status, payload


def test_dashboard_post_steering_enqueues_for_the_running_agent() -> None:
    """POST /api/steering must land in the live agent's inbox, which is what
    the running tool loop drains — without this the queue has no input."""

    class FakeAgent:
        def __init__(self) -> None:
            self._queue = SteeringQueue()

        def steering_queue(self) -> SteeringQueue:
            return self._queue

    agent = FakeAgent()
    with _stubbed_chat_service(agent):
        status, payload = _post_steering(
            _quiet_handler_class(), {"text": "use the fast path"}
        )
    assert status == 200
    assert payload["ok"] is True
    assert payload["pending"] == 1
    # The running loop drains exactly what the page posted.
    assert agent._queue.drain() == ["use the fast path"]


def test_dashboard_post_steering_rejects_cross_origin() -> None:
    """Steering injects text into a live run, so it gets the same CSRF guard
    as every other POST on the dashboard."""

    class FakeAgent:
        def steering_queue(self) -> SteeringQueue:
            return SteeringQueue()

    status, _payload = _post_steering(
        _quiet_handler_class(),
        {"text": "injected"},
        origin="https://evil.example.com",
    )
    assert status == 403


def test_rejected_cross_origin_post_does_not_abort_the_connection() -> None:
    """Regression (WinError 10053): the 403 must actually reach the client.

    The CSRF guard answered while the request body was still unread.  On
    Windows the teardown of a connection with bytes left in the receive buffer
    is an ABORT, and it reached urllib before the response did
    (``ConnectionAbortedError`` instead of a readable 403).  A body larger than
    the socket buffer guarantees the bytes are genuinely in flight, so this is
    the draining in ``_reject_post`` — not the small-body timing — that keeps
    the rejection deliverable.
    """

    class FakeAgent:
        def __init__(self) -> None:
            self._queue = SteeringQueue()

        def steering_queue(self) -> SteeringQueue:
            return self._queue

    agent = FakeAgent()
    with _stubbed_chat_service(agent):
        status, _payload = _post_steering(
            _quiet_handler_class(),
            {"text": "x" * 32_000},
            origin="https://evil.example.com",
        )
    assert status == 403
    # The guard rejects before any work: nothing was enqueued for the run.
    assert agent._queue.pending() == 0


def test_dashboard_post_steering_without_chat_is_a_clean_error() -> None:
    """A metrics-only dashboard has no live agent: answer JSON, never 500."""

    class Handler(DashboardAPIHandler):
        def log_message(self, *args: Any) -> None:
            pass

    Handler._chat = None
    status, payload = _post_steering(Handler, {"text": "injected"})
    assert status == 200
    assert payload["ok"] is False
    assert "not configured" in payload["error"]


def test_dashboard_post_steering_blank_text_is_not_queued() -> None:
    """Blank text must not occupy queue space (push() rejects it)."""

    class FakeAgent:
        def __init__(self) -> None:
            self._queue = SteeringQueue()

        def steering_queue(self) -> SteeringQueue:
            return self._queue

    agent = FakeAgent()
    with _stubbed_chat_service(agent):
        status, payload = _post_steering(
            _quiet_handler_class(), {"text": "   "}
        )
    assert status == 200
    assert payload["ok"] is False
    assert payload["pending"] == 0


def _get_steering(handler_cls, query: str = "") -> tuple[int, dict]:
    """GET /api/steering[?query] against a handler with the stubbed chat."""
    httpd = ThreadingHTTPServer(("localhost", 0), handler_cls)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://localhost:{httpd.server_address[1]}/api/steering{query}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            status, payload = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        status, payload = exc.code, {}
    finally:
        httpd.shutdown()
        httpd.server_close()
    return status, payload


def test_dashboard_get_steering_polls_pending_count() -> None:
    """GET counts what is waiting so a page can show '1 message queued'."""

    class FakeAgent:
        def __init__(self) -> None:
            self._queue = SteeringQueue()

        def steering_queue(self) -> SteeringQueue:
            return self._queue

    agent = FakeAgent()
    agent._queue.push("hold on")
    with _stubbed_chat_service(agent):
        status, payload = _get_steering(_quiet_handler_class())
    assert status == 200
    assert payload["pending"] == 1
    # A plain poll must NOT consume: the running loop drains, not the page.
    assert agent._queue.pending() == 1


def test_dashboard_get_steering_drain_returns_messages_once() -> None:
    """?drain=1 hands the messages over and empties the queue."""

    class FakeAgent:
        def __init__(self) -> None:
            self._queue = SteeringQueue()

        def steering_queue(self) -> SteeringQueue:
            return self._queue

    agent = FakeAgent()
    agent._queue.push("first")
    agent._queue.push("second")
    with _stubbed_chat_service(agent):
        status, payload = _get_steering(_quiet_handler_class(), "?drain=1")
    assert status == 200
    assert payload["messages"] == ["first", "second"]
    assert payload["pending"] == 0


# ── regression: metrics-only dashboard must not inherit a stale chat service ──


def test_subclass_chat_override_beats_base_class_wiring() -> None:
    """Regression: a subclass declaring ``_chat = None`` is a metrics-only handler.

    ``DashboardAPIServer.configure()`` wires ``_chat`` on
    ``DashboardAPIHandler`` itself.  ``_chat_service()`` used to read
    ``DashboardAPIHandler._chat`` by name, so the base-class value ALWAYS won
    and ``Handler._chat = None`` was silently ignored — a metrics-only
    dashboard answered "ok: true" from a service it did not own.
    """

    class MetricsOnly(DashboardAPIHandler):
        _chat = None

        def log_message(self, *args: Any) -> None:
            pass

    with _stubbed_chat_service(object()):  # base class holds a live service
        assert MetricsOnly._chat is None
        handler = object.__new__(MetricsOnly)  # no request needed for the lookup
        assert handler._chat_service() is None


def test_conftest_fixture_restores_dashboard_handler_wiring() -> None:
    """Regression: leaked class wiring must not survive a test.

    ``test_build_dashboard_applies_default_rules`` wires a chat service and
    left it on the class, so a later "no live agent" test answered from a dead
    stub.  The autouse ``_restore_dashboard_handler_state`` fixture in
    conftest.py must put every wired attribute back.
    """
    import conftest as _conftest
    from agent_core.monitoring.dashboard_api import DashboardAPIHandler

    fixture_body = _conftest._restore_dashboard_handler_state._get_wrapped_function()
    saved = DashboardAPIHandler._chat
    gen = fixture_body()
    next(gen)  # enter: snapshot taken
    try:
        DashboardAPIHandler._chat = "LEAKED-SERVICE"
        with pytest.raises(StopIteration):  # exit: teardown restores, then ends
            next(gen)
        assert DashboardAPIHandler._chat is saved
    finally:
        DashboardAPIHandler._chat = saved
