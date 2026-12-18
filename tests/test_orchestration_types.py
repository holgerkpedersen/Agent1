"""Characterization tests for agent_core.orchestration.types.

Covers MessageType, AgentMessage, TaskStatus, and TaskNode.
"""

from __future__ import annotations


from agent_core.orchestration.types import (
    AgentMessage,
    MessageType,
    TaskNode,
    TaskStatus,
)


class TestMessageType:
    def test_task_request_value(self):
        assert MessageType.TASK_REQUEST.value == "task_request"

    def test_status_update_value(self):
        assert MessageType.STATUS_UPDATE.value == "status_update"

    def test_result_share_value(self):
        assert MessageType.RESULT_SHARE.value == "result_share"

    def test_query_value(self):
        assert MessageType.QUERY.value == "query"


class TestAgentMessage:
    def test_creation_with_all_fields(self):
        msg = AgentMessage(
            sender_id="agent_1",
            receiver_id="agent_2",
            message_type=MessageType.TASK_REQUEST,
            content={"task": "test"},
            timestamp=1234567890.0,
            message_id="custom_id",
        )
        assert msg.sender_id == "agent_1"
        assert msg.receiver_id == "agent_2"
        assert msg.message_type == MessageType.TASK_REQUEST
        assert msg.content == {"task": "test"}
        assert msg.timestamp == 1234567890.0
        assert msg.message_id == "custom_id"

    def test_auto_generates_message_id_when_empty(self):
        msg = AgentMessage(
            sender_id="agent_1",
            receiver_id=None,
            message_type=MessageType.QUERY,
            content={},
            timestamp=1234567890.0,
            message_id="",  # Empty, should be auto-generated
        )
        assert msg.message_id != ""
        assert len(msg.message_id) > 0

    def test_auto_generates_uuid_when_not_provided(self):
        msg = AgentMessage(
            sender_id="agent_1",
            receiver_id=None,
            message_type=MessageType.STATUS_UPDATE,
            content={"status": "ok"},
            timestamp=1234567890.0,
        )
        assert msg.message_id != ""
        # Should be a valid UUID format
        assert len(msg.message_id) == 36

    def test_receiver_id_can_be_none(self):
        msg = AgentMessage(
            sender_id="agent_1",
            receiver_id=None,
            message_type=MessageType.RESULT_SHARE,
            content={},
            timestamp=1234567890.0,
        )
        assert msg.receiver_id is None


class TestTaskStatus:
    def test_pending_value(self):
        assert TaskStatus.PENDING.value == "pending"

    def test_running_value(self):
        assert TaskStatus.RUNNING.value == "running"

    def test_completed_value(self):
        assert TaskStatus.COMPLETED.value == "completed"

    def test_failed_value(self):
        assert TaskStatus.FAILED.value == "failed"

    def test_blocked_value(self):
        assert TaskStatus.BLOCKED.value == "blocked"


class TestTaskNode:
    def test_creation_with_all_fields(self):
        task = TaskNode(
            task_id="task_1",
            name="Test Task",
            description="A test task",
            dependencies=["dep_1", "dep_2"],
            status=TaskStatus.RUNNING,
            assigned_agent="agent_1",
            priority=5,
        )
        assert task.task_id == "task_1"
        assert task.name == "Test Task"
        assert task.description == "A test task"
        assert task.dependencies == ["dep_1", "dep_2"]
        assert task.status == TaskStatus.RUNNING
        assert task.assigned_agent == "agent_1"
        assert task.priority == 5

    def test_default_status_is_pending(self):
        task = TaskNode(
            task_id="task_1",
            name="Test",
            description="Test",
            dependencies=[],
        )
        assert task.status == TaskStatus.PENDING

    def test_default_assigned_agent_is_none(self):
        task = TaskNode(
            task_id="task_1",
            name="Test",
            description="Test",
            dependencies=[],
        )
        assert task.assigned_agent is None

    def test_default_priority_is_zero(self):
        task = TaskNode(
            task_id="task_1",
            name="Test",
            description="Test",
            dependencies=[],
        )
        assert task.priority == 0

    def test_dependencies_can_be_empty_list(self):
        task = TaskNode(
            task_id="task_1",
            name="Test",
            description="Test",
            dependencies=[],
        )
        assert task.dependencies == []
