"""Characterization tests for agent_core.routing.bus (RoutingBus).

Covers handler registration, subscriptions, send/broadcast error handling,
and the task-graph execution walk (including cycle termination).
"""

from __future__ import annotations

import pytest

from agent_core.routing.bus import (
    Message,
    MessageType,
    RoutingBus,
    RoutingError,
    TaskNode,
)


# ---------------------------------------------------------------------------
# Handler registration / subscription
# ---------------------------------------------------------------------------
class TestHandlersAndSubscriptions:
    def test_register_and_send(self):
        bus = RoutingBus()
        bus.register_handler("svc", lambda msg: "ok")
        assert bus.send("svc", {"a": 1}) == "ok"

    def test_send_to_unknown_destination_returns_none(self):
        bus = RoutingBus()
        assert bus.send("nobody", {}) is None

    def test_unregister_existing(self):
        bus = RoutingBus()
        bus.register_handler("svc", lambda msg: None)
        assert bus.unregister_handler("svc") is True
        assert bus.send("svc", {}) is None

    def test_unregister_missing_returns_false(self):
        bus = RoutingBus()
        assert bus.unregister_handler("ghost") is False

    def test_subscribe_deduplicates(self):
        bus = RoutingBus()
        bus.register_handler("a", lambda msg: 1)
        bus.subscribe(MessageType.EVENT, "a")
        bus.subscribe(MessageType.EVENT, "a")
        results = bus.broadcast({"x": 1})
        assert results == [1]  # only one delivery despite double subscribe

    def test_unsubscribe(self):
        bus = RoutingBus()
        bus.register_handler("a", lambda msg: 1)
        bus.subscribe(MessageType.EVENT, "a")
        assert bus.unsubscribe(MessageType.EVENT, "a") is True
        assert bus.broadcast({"x": 1}) == []

    def test_unsubscribe_missing_returns_false(self):
        bus = RoutingBus()
        assert bus.unsubscribe(MessageType.EVENT, "ghost") is False


# ---------------------------------------------------------------------------
# send error handling
# ---------------------------------------------------------------------------
class TestSendErrors:
    def test_routing_error_propagates(self):
        bus = RoutingBus()

        def handler(msg):
            raise RoutingError("boom")

        bus.register_handler("svc", handler)
        with pytest.raises(RoutingError, match="boom"):
            bus.send("svc", {})

    def test_generic_exception_returns_none_and_broadcasts_failure(self):
        bus = RoutingBus()
        failures: list = []

        def bad(msg):
            raise ValueError("handler exploded")

        bus.register_handler("svc", bad)
        bus.register_handler(
            "watcher", lambda msg: failures.append(str(msg.message))
        )
        bus.subscribe(MessageType.TASK_FAILURE, "watcher")

        assert bus.send("svc", {}) is None
        assert len(failures) == 1
        assert "handler exploded" in failures[0]


# ---------------------------------------------------------------------------
# broadcast
# ---------------------------------------------------------------------------
class TestBroadcast:
    def test_broadcast_delivers_to_subscribers_only(self):
        bus = RoutingBus()
        bus.register_handler("sub", lambda msg: "r")
        bus.register_handler("unsubbed", lambda msg: "ignored")
        bus.subscribe(MessageType.EVENT, "sub")

        results = bus.broadcast({"k": "v"})
        assert results == ["r"]

    def test_broadcast_skips_none_results(self):
        bus = RoutingBus()
        bus.register_handler("quiet", lambda msg: None)
        bus.subscribe(MessageType.EVENT, "quiet")
        assert bus.broadcast({}) == []

    def test_broadcast_survives_failing_subscriber(self):
        bus = RoutingBus()

        def bad(msg):
            raise RuntimeError("nope")

        bus.register_handler("bad", bad)
        bus.register_handler("good", lambda msg: "ok")
        bus.subscribe(MessageType.EVENT, "bad")
        bus.subscribe(MessageType.EVENT, "good")

        results = bus.broadcast({})
        assert results == ["ok"]


# ---------------------------------------------------------------------------
# Task graph execution
# ---------------------------------------------------------------------------
class TestTaskGraph:
    def test_add_and_execute_single_task(self):
        bus = RoutingBus()
        bus.add_task(TaskNode("t1"))
        result = bus.execute_task("t1")
        assert result == {"status": "executed", "task": "t1"}

    def test_execute_unknown_task_raises(self):
        bus = RoutingBus()
        with pytest.raises(RoutingError, match="not found"):
            bus.execute_task("ghost")

    def test_remove_task(self):
        bus = RoutingBus()
        bus.add_task(TaskNode("t1"))
        assert bus.remove_task("t1") is True
        assert bus.remove_task("t1") is False

    def test_execute_graph_respects_dependencies_order(self):
        bus = RoutingBus()
        # Characterized behavior: execute_task returns a dict directly and
        # does NOT invoke registered handlers — order is observed via the
        # results dict insertion order (dependencies first).
        bus.add_task(TaskNode("a"))
        bus.add_task(TaskNode("b", ["a"]))

        results = bus.execute_graph("b")
        assert list(results) == ["a", "b"]  # dependency 'a' executed first

    def test_execute_graph_cycle_terminates(self):
        bus = RoutingBus()
        # a -> b -> a cycle must not overflow the stack
        bus.add_task(TaskNode("a", ["b"]))
        bus.add_task(TaskNode("b", ["a"]))
        results = bus.execute_graph("a")
        assert set(results) == {"a", "b"}

    def test_execute_graph_missing_start_raises(self):
        bus = RoutingBus()
        with pytest.raises(RoutingError, match="not found"):
            bus.execute_graph("ghost")

    def test_execute_graph_missing_dependency_raises(self):
        bus = RoutingBus()
        bus.add_task(TaskNode("a", ["missing-dep"]))
        with pytest.raises(RoutingError):
            bus.execute_graph("a")

    def test_diamond_dependencies_execute_once(self):
        bus = RoutingBus()
        # Diamond: bottom -> left/right -> top. 'top' must execute exactly
        # once (visited-set guard) and appear before its dependents.
        bus.add_task(TaskNode("bottom", ["left", "right"]))
        bus.add_task(TaskNode("left", ["top"]))
        bus.add_task(TaskNode("right", ["top"]))
        bus.add_task(TaskNode("top"))

        results = bus.execute_graph("bottom")
        assert len(results) == 4
        order = list(results)
        assert order.index("top") < order.index("left")
        assert order.index("top") < order.index("right")
        assert order[-1] == "bottom"


# ---------------------------------------------------------------------------
# Message / TaskNode basics
# ---------------------------------------------------------------------------
class TestBasics:
    def test_message_carries_cause(self):
        err = ValueError("x")
        msg = Message("oops", cause=err)
        assert msg.message == "oops"
        assert msg.cause is err

    def test_task_node_default_dependencies_empty_list(self):
        node = TaskNode("t")
        assert node.dependencies == []
