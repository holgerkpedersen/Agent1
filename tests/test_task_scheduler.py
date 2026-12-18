"""Characterization tests for agent_core.orchestration.task_scheduler.

Covers the inner DependencyGraph (add/update/topological order) and the
async TaskScheduler (scheduling, execution, status publishing, snapshot).
"""

from __future__ import annotations

import asyncio

import pytest

from agent_core.orchestration.task_scheduler import (
    DependencyGraph,
    TaskScheduler,
)
from agent_core.orchestration.types import AgentMessage, TaskNode, TaskStatus


# ---------------------------------------------------------------------------
# Inner DependencyGraph
# ---------------------------------------------------------------------------
class TestDependencyGraph:
    def test_add_task_and_get(self):
        g = DependencyGraph()
        node = TaskNode(task_id="t1", name="first", description="", dependencies=[])
        g.add_task(node)
        assert g.get_task("t1") is node

    def test_duplicate_task_id_raises(self):
        g = DependencyGraph()
        g.add_task(TaskNode("t1", "n", "", []))
        with pytest.raises(ValueError, match="Duplicate"):
            g.add_task(TaskNode("t1", "n2", "", []))

    def test_missing_dependency_raises(self):
        g = DependencyGraph()
        with pytest.raises(ValueError, match="does not exist"):
            g.add_task(TaskNode("t1", "n", "", ["ghost"]))

    def test_update_status_unknown_raises(self):
        g = DependencyGraph()
        with pytest.raises(ValueError, match="Unknown task"):
            g.update_status("ghost", TaskStatus.RUNNING)

    def test_get_ready_tasks_respects_dependencies(self):
        g = DependencyGraph()
        g.add_task(TaskNode("a", "a", "", []))
        g.add_task(TaskNode("b", "b", "", ["a"]))
        ready = [n.task_id for n in g.get_ready_tasks()]
        assert ready == ["a"]  # b blocked until a resolves

    def test_get_ready_after_dependency_completed(self):
        g = DependencyGraph()
        g.add_task(TaskNode("a", "a", "", []))
        g.add_task(TaskNode("b", "b", "", ["a"]))
        g.update_status("a", TaskStatus.COMPLETED)
        ready = [n.task_id for n in g.get_ready_tasks()]
        assert "b" in ready

    def test_topological_order(self):
        g = DependencyGraph()
        g.add_task(TaskNode("a", "a", "", []))
        g.add_task(TaskNode("b", "b", "", ["a"]))
        order = g.topological_order()
        assert order.index("a") < order.index("b")

    def test_topological_order_cycle_raises(self):
        # Build a cycle manually since add_task forbids forward deps
        g = DependencyGraph()
        g.add_task(TaskNode("a", "a", "", []))
        g.add_task(TaskNode("b", "b", "", ["a"]))
        g._dependencies["a"].add("b")  # inject cycle a <-> b
        with pytest.raises(ValueError, match="Cycle"):
            g.topological_order()

    def test_all_tasks(self):
        g = DependencyGraph()
        g.add_task(TaskNode("x", "x", "", []))
        assert len(g.all_tasks()) == 1


# ---------------------------------------------------------------------------
# TaskScheduler — sync surface
# ---------------------------------------------------------------------------
class TestSchedulerSync:
    def test_register_and_unregister_executor(self):
        s = TaskScheduler()

        async def ex(data):
            return {"ok": True}

        s.register_executor("t1", ex)
        assert s.unregister_executor("t1") is True
        assert s.unregister_executor("t1") is False

    def test_schedule_unknown_task_returns_false(self):
        s = TaskScheduler()
        assert s.schedule_task("ghost") is False

    def test_schedule_pending_task(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))
        assert s.schedule_task("t1") is True
        assert s.scheduled_count() == 1

    def test_cancel_schedule(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))
        s.schedule_task("t1")
        assert s.cancel_schedule("t1") is True
        assert s.cancel_schedule("t1") is False

    def test_subscribe_unsubscribe(self):
        s = TaskScheduler()
        handler = lambda msg: None  # noqa: E731
        assert s.subscribe(handler) is True
        assert s.subscribe(handler) is False  # dedup
        assert s.unsubscribe(handler) is True
        assert s.unsubscribe(handler) is False

    def test_pending_count(self):
        s = TaskScheduler()
        s.add_task(TaskNode("a", "a", "", []))
        s.add_task(TaskNode("b", "b", "", []))
        assert s.pending_count() == 2


# ---------------------------------------------------------------------------
# TaskScheduler — async execution
# ---------------------------------------------------------------------------
class TestSchedulerAsync:
    @pytest.mark.asyncio
    async def test_execute_task_success(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))

        async def executor(data):
            return {"success": True, "value": 42}

        s.register_executor("t1", executor)
        await s._execute_task("t1", "agent-x")

        result = s.get_result("t1")
        assert result == {"success": True, "value": 42}
        node = s._graph.get_task("t1")
        assert node.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_execute_task_no_executor_marks_failed(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))
        await s._execute_task("t1", "")
        result = s.get_result("t1")
        assert result["success"] is False
        assert result["status"] == "no_executor"

    @pytest.mark.asyncio
    async def test_execute_task_exception_marks_failed(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))

        async def bad(data):
            raise RuntimeError("boom")

        s.register_executor("t1", bad)
        await s._execute_task("t1", "")
        result = s.get_result("t1")
        assert result["success"] is False
        assert "boom" in result["error"]
        assert s._graph.get_task("t1").status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_dependency_results_passed_as_input(self):
        s = TaskScheduler()
        s.add_task(TaskNode("dep", "d", "", []))
        s.add_task(TaskNode("main", "m", "", ["dep"]))

        async def dep_ex(data):
            return {"val": "from-dep"}

        received: dict = {}

        async def main_ex(data):
            received.update(data)
            return {"ok": True}

        s.register_executor("dep", dep_ex)
        s.register_executor("main", main_ex)
        await s._execute_task("dep", "")
        await s._execute_task("main", "")
        assert received == {"dep": {"val": "from-dep"}}

    @pytest.mark.asyncio
    async def test_status_update_published_to_subscribers(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))
        messages: list[AgentMessage] = []
        s.subscribe(lambda msg: messages.append(msg))

        async def ex(data):
            return {"done": True}

        s.register_executor("t1", ex)
        await s._execute_task("t1", "sender-1")
        assert len(messages) == 1
        assert messages[0].content["task_id"] == "t1"
        assert messages[0].content["status"] == "completed"

    @pytest.mark.asyncio
    async def test_handler_exception_is_isolated(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))

        def bad_handler(msg):
            raise ValueError("handler broke")

        s.subscribe(bad_handler)

        async def ex(data):
            return {}

        s.register_executor("t1", ex)
        # Must not raise despite handler failure
        await s._execute_task("t1", "")
        assert s.get_result("t1") == {}

    @pytest.mark.asyncio
    async def test_snapshot_structure(self):
        s = TaskScheduler()
        s.add_task(TaskNode("a", "task-a", "", [], priority=3))
        snap = s.snapshot()
        assert "tasks" in snap
        assert snap["tasks"][0]["task_id"] == "a"
        assert snap["tasks"][0]["priority"] == 3
        assert snap["topological_order"] == ["a"]

    @pytest.mark.asyncio
    async def test_start_stop_lifecycle(self):
        s = TaskScheduler()
        await s.start()
        assert s._running is True
        await s.stop()
        assert s._running is False

    @pytest.mark.asyncio
    async def test_monitor_dispatches_due_task(self):
        s = TaskScheduler()
        s.add_task(TaskNode("t1", "n", "", []))

        async def ex(data):
            return {"ran": True}

        s.register_executor("t1", ex)
        s.schedule_task("t1", delay_seconds=0.0)
        await s.start()
        # Give the monitor loop time to pick up the due task
        for _ in range(20):
            await asyncio.sleep(0.05)
            if s.get_result("t1") is not None:
                break
        await s.stop()
        assert s.get_result("t1") == {"ran": True}
