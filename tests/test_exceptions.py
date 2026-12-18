"""Characterization tests for agent_core.exceptions.

Covers all exception classes and their inheritance/attributes.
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

    def test_can_raise_and_catch_as_base(self):
        with pytest.raises(AgentBaseError):
            raise AgentBaseError("base error")

    def test_message_preserved(self):
        err = AgentBaseError("some message")
        assert str(err) == "some message"


class TestFileOperationError:
    def test_inherits_from_base(self):
        assert issubclass(FileOperationError, AgentBaseError)

    def test_stores_path(self):
        err = FileOperationError("file not found", path="/tmp/x.txt")
        assert err.path == "/tmp/x.txt"
        assert str(err) == "file not found"

    def test_path_defaults_to_none(self):
        err = FileOperationError("no path given")
        assert err.path is None


class TestSecurityViolationError:
    def test_inherits_from_base(self):
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_can_raise(self):
        with pytest.raises(SecurityViolationError):
            raise SecurityViolationError("blocked")


class TestConfigurationError:
    def test_inherits_from_base(self):
        assert issubclass(ConfigurationError, AgentBaseError)

    def test_can_raise(self):
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("bad config")


class TestToolExecutionError:
    def test_inherits_from_base(self):
        assert issubclass(ToolExecutionError, AgentBaseError)

    def test_stores_tool_name(self):
        err = ToolExecutionError("read_file", "permission denied")
        assert err.tool_name == "read_file"

    def test_message_format(self):
        err = ToolExecutionError("write_file", "disk full")
        assert str(err) == "Tool 'write_file' failed: disk full"


class TestSemanticIndexError:
    def test_inherits_from_base(self):
        assert issubclass(SemanticIndexError, AgentBaseError)

    def test_can_raise(self):
        with pytest.raises(SemanticIndexError):
            raise SemanticIndexError("index failed")


class TestAllExports:
    def test_all_list_contains_expected_names(self):
        import agent_core.exceptions as exc_mod

        expected = {
            "AgentBaseError",
            "FileOperationError",
            "SecurityViolationError",
            "ConfigurationError",
            "ToolExecutionError",
            "SemanticIndexError",
            "ErrorHandlerResult",
        }
        assert set(exc_mod.__all__) == expected
