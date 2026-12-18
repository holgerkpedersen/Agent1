"""Characterization tests for agent_core.exceptions.

Covers all exception classes and their attributes/inheritance.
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


# ---------------------------------------------------------------------------
# AgentBaseError
# ---------------------------------------------------------------------------
class TestAgentBaseError:
    def test_is_exception(self):
        assert issubclass(AgentBaseError, Exception)

    def test_catchable_as_base(self):
        with pytest.raises(AgentBaseError):
            raise AgentBaseError("base error")


# ---------------------------------------------------------------------------
# FileOperationError
# ---------------------------------------------------------------------------
class TestFileOperationError:
    def test_inherits_from_base(self):
        assert issubclass(FileOperationError, AgentBaseError)

    def test_stores_path(self):
        err = FileOperationError("file not found", path="/tmp/x.txt")
        assert err.path == "/tmp/x.txt"
        assert str(err) == "file not found"

    def test_path_defaults_to_none(self):
        err = FileOperationError("oops")
        assert err.path is None


# ---------------------------------------------------------------------------
# SecurityViolationError
# ---------------------------------------------------------------------------
class TestSecurityViolationError:
    def test_inherits_from_base(self):
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_catchable_as_base(self):
        with pytest.raises(AgentBaseError):
            raise SecurityViolationError("forbidden")


# ---------------------------------------------------------------------------
# ConfigurationError
# ---------------------------------------------------------------------------
class TestConfigurationError:
    def test_inherits_from_base(self):
        assert issubclass(ConfigurationError, AgentBaseError)

    def test_catchable_as_base(self):
        with pytest.raises(AgentBaseError):
            raise ConfigurationError("bad config")


# ---------------------------------------------------------------------------
# ToolExecutionError
# ---------------------------------------------------------------------------
class TestToolExecutionError:
    def test_inherits_from_base(self):
        assert issubclass(ToolExecutionError, AgentBaseError)

    def test_stores_tool_name(self):
        err = ToolExecutionError("shell", "command failed")
        assert err.tool_name == "shell"

    def test_message_format(self):
        err = ToolExecutionError("read", "file too large")
        assert str(err) == "Tool 'read' failed: file too large"


# ---------------------------------------------------------------------------
# SemanticIndexError
# ---------------------------------------------------------------------------
class TestSemanticIndexError:
    def test_inherits_from_base(self):
        assert issubclass(SemanticIndexError, AgentBaseError)

    def test_catchable_as_base(self):
        with pytest.raises(AgentBaseError):
            raise SemanticIndexError("index corrupt")


# ---------------------------------------------------------------------------
# __all__ exports
# ---------------------------------------------------------------------------
class TestAllExports:
    def test_all_list_contains_expected(self):
        from agent_core import exceptions as mod

        expected = {
            "AgentBaseError",
            "FileOperationError",
            "SecurityViolationError",
            "ConfigurationError",
            "ToolExecutionError",
            "SemanticIndexError",
            "ErrorHandlerResult",
        }
        assert set(mod.__all__) == expected
