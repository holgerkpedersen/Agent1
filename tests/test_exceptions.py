"""Characterization tests for agent_core.exceptions.

Covers all exception classes and their attributes.
"""

from __future__ import annotations

import pytest

from agent_core.exceptions import (
    AgentBaseError,
    ConfigurationError,
    FileOperationError,
    SecurityViolationError,
    SemanticIndexError,
    ToolExecutionError,
)


class TestAgentBaseError:
    def test_is_exception(self):
        assert issubclass(AgentBaseError, Exception)

    def test_can_be_raised_and_caught(self):
        with pytest.raises(AgentBaseError):
            raise AgentBaseError("test error")

    def test_message_preserved(self):
        err = AgentBaseError("custom message")
        assert str(err) == "custom message"


class TestFileOperationError:
    def test_is_agent_base_error(self):
        assert issubclass(FileOperationError, AgentBaseError)

    def test_stores_path(self):
        err = FileOperationError("file not found", path="/some/path")
        assert err.path == "/some/path"

    def test_message_preserved(self):
        err = FileOperationError("operation failed")
        assert str(err) == "operation failed"

    def test_path_defaults_to_none(self):
        err = FileOperationError("no path given")
        assert err.path is None


class TestSecurityViolationError:
    def test_is_agent_base_error(self):
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_can_be_raised(self):
        with pytest.raises(SecurityViolationError):
            raise SecurityViolationError("unauthorized access")


class TestConfigurationError:
    def test_is_agent_base_error(self):
        assert issubclass(ConfigurationError, AgentBaseError)

    def test_can_be_raised(self):
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("invalid config")


class TestToolExecutionError:
    def test_is_agent_base_error(self):
        assert issubclass(ToolExecutionError, AgentBaseError)

    def test_stores_tool_name(self):
        err = ToolExecutionError("my_tool", "timeout occurred")
        assert err.tool_name == "my_tool"

    def test_message_includes_tool_name(self):
        err = ToolExecutionError("search", "not found")
        assert "search" in str(err)
        assert "not found" in str(err)


class TestSemanticIndexError:
    def test_is_agent_base_error(self):
        assert issubclass(SemanticIndexError, AgentBaseError)

    def test_can_be_raised(self):
        with pytest.raises(SemanticIndexError):
            raise SemanticIndexError("index corrupted")


class TestAllExports:
    def test_all_list_contains_expected(self):
        from agent_core import exceptions

        expected = {
            "AgentBaseError",
            "FileOperationError",
            "SecurityViolationError",
            "ConfigurationError",
            "ToolExecutionError",
            "SemanticIndexError",
            "ErrorHandlerResult",
        }
        assert set(exceptions.__all__) == expected
