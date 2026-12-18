"""Characterization tests for agent_core.exceptions.

Covers the exception hierarchy and custom __init__ signatures.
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


class TestFileOperationError:
    def test_stores_path_attribute(self):
        err = FileOperationError("file not found", path="/tmp/x.py")
        assert err.path == "/tmp/x.py"
        assert str(err) == "file not found"

    def test_path_defaults_to_none(self):
        err = FileOperationError("no path given")
        assert err.path is None

    def test_is_subclass_of_base(self):
        assert issubclass(FileOperationError, AgentBaseError)


class TestSecurityViolationError:
    def test_is_subclass_of_base(self):
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_can_raise(self):
        with pytest.raises(SecurityViolationError, match="unauthorized"):
            raise SecurityViolationError("unauthorized access")


class TestConfigurationError:
    def test_is_subclass_of_base(self):
        assert issubclass(ConfigurationError, AgentBaseError)


class TestToolExecutionError:
    def test_stores_tool_name_and_formats_message(self):
        err = ToolExecutionError("read_file", "timeout after 30s")
        assert err.tool_name == "read_file"
        assert "read_file" in str(err)
        assert "timeout after 30s" in str(err)

    def test_is_subclass_of_base(self):
        assert issubclass(ToolExecutionError, AgentBaseError)


class TestSemanticIndexError:
    def test_is_subclass_of_base(self):
        assert issubclass(SemanticIndexError, AgentBaseError)
