"""Characterization tests for agent_core.orchestration.types."""

from __future__ import annotations

import time
from agent_core.orchestration.types import (
    MessageType,
    AgentMessage,
    TaskStatus,
    TaskNode,
)


class TestMessageType:
    def test_enum_values(self):
        assert MessageType.TASK_REQUEST.value == "task_request"
        assert MessageType.STATUS_UPDATE.value == "status_update"
        assert MessageType.RESULT_SHARE.value == "result_share"
        assert MessageType.QUERY.value == "query"

    def test_all_members_exist(self):
        members = list(MessageType)
        assert len(members) == 4


class TestAgentMessage:
    def test_auto_generates_message_id(self):
        msg = AgentMessage(
            sender_id="agent1",
            receiver_id="agent2",
            message_type=MessageType.TASK_REQUEST,
            content={"task": "test"},
            timestamp=time.time(),
        )
        assert msg.message_id != ""
        assert len(msg.message_id) > 0

    def test_explicit_message_id_preserved(self):
        msg = AgentMessage(
            sender_id="agent1",
            receiver_id=None,
            message_type=MessageType.QUERY,
            content={},
            timestamp=time.time(),
            message_id="custom-id-123",
        )
        assert msg.message_id == "custom-id-123"

    def test_fields_stored_correctly(self):
        ts = time.time()
        msg = AgentMessage(
            sender_id="sender",
            receiver_id="receiver",
            message_type=MessageType.STATUS_UPDATE,
            content={"status": "ok"},
            timestamp=ts,
        )
        assert msg.sender_id == "sender"
        assert msg.receiver_id == "receiver"
        assert msg.message_type == MessageType.STATUS_UPDATE
        assert msg.content == {"status": "ok"}
        assert msg.timestamp == ts


class TestTaskStatus:
    def test_enum_values(self):
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.RUNNING.value == "running"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"
        assert TaskStatus.BLOCKED.value == "blocked"

    def test_all_members_exist(self):
        members = list(TaskStatus)
        assert len(members) == 5


class TestTaskNode:
    def test_defaults(self):
        task = TaskNode(
            task_id="task-1",
            name="Test Task",
            description="A test task",
            dependencies=[],
        )
        assert task.status == TaskStatus.PENDING
        assert task.assigned_agent is None
        assert task.priority == 0

    def test_custom_values(self):
        task = TaskNode(
            task_id="task-2",
            name="Custom Task",
            description="With custom fields",
            dependencies=["dep-1", "dep-2"],
            status=TaskStatus.RUNNING,
            assigned_agent="agent-x",
            priority=5,
        )
        assert task.task_id == "task-2"
        assert task.dependencies == ["dep-1", "dep-2"]
        assert task.status == TaskStatus.RUNNING
        assert task.assigned_agent == "agent-x"
        assert task.priority == 5

    def test_equality(self):
        task1 = TaskNode(task_id="t1", name="Task", description="", dependencies=[])
        task2 = TaskNode(task_id="t1", name="Task", description="", dependencies=[])
        assert task1 == task2


class TestExports:
    def test_all_exports_exist(self):
        from agent_core.orchestration import types

        for name in types.__all__:
            assert hasattr(types, name), f"{name} missing"
