"""Characterization tests for exceptions.py.

Tests the exception hierarchy and error handling types.
"""

from __future__ import annotations

import pytest

from agent_core.exceptions import (
    AgentBaseError,
    ConfigurationError,
    FileOperationError,
    SemanticIndexError,
    SecurityViolationError,
    ToolExecutionError,
)


class TestAgentBaseError:
    """Test AgentBaseError base exception."""

    def test_is_exception_subclass(self):
        """AgentBaseError is a subclass of Exception."""
        assert issubclass(AgentBaseError, Exception)

    def test_can_raise_and_catch(self):
        """Can raise and catch AgentBaseError."""
        with pytest.raises(AgentBaseError):
            raise AgentBaseError("test error")

    def test_message_preserved(self):
        """Exception message is preserved."""
        exc = AgentBaseError("specific message")
        assert str(exc) == "specific message"


class TestFileOperationError:
    """Test FileOperationError exception."""

    def test_is_agent_base_error_subclass(self):
        """FileOperationError inherits from AgentBaseError."""
        assert issubclass(FileOperationError, AgentBaseError)

    def test_stores_path_attribute(self):
        """Stores path attribute when provided."""
        exc = FileOperationError("file not found", path="/tmp/missing.txt")
        assert exc.path == "/tmp/missing.txt"
        assert str(exc) == "file not found"

    def test_path_defaults_to_none(self):
        """Path defaults to None when not provided."""
        exc = FileOperationError("operation failed")
        assert exc.path is None

    def test_can_catch_as_agent_base_error(self):
        """Can catch FileOperationError as AgentBaseError."""
        with pytest.raises(AgentBaseError):
            raise FileOperationError("test", path="/some/path")


class TestSecurityViolationError:
    """Test SecurityViolationError exception."""

    def test_is_agent_base_error_subclass(self):
        """SecurityViolationError inherits from AgentBaseError."""
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_can_raise_and_catch(self):
        """Can raise and catch SecurityViolationError."""
        with pytest.raises(SecurityViolationError):
            raise SecurityViolationError("unauthorized access")

    def test_message_preserved(self):
        """Exception message is preserved."""
        exc = SecurityViolationError("access denied")
        assert str(exc) == "access denied"


class TestConfigurationError:
    """Test ConfigurationError exception."""

    def test_is_agent_base_error_subclass(self):
        """ConfigurationError inherits from AgentBaseError."""
        assert issubclass(ConfigurationError, AgentBaseError)

    def test_can_raise_and_catch(self):
        """Can raise and catch ConfigurationError."""
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("invalid config")

    def test_message_preserved(self):
        """Exception message is preserved."""
        exc = ConfigurationError("missing required field")
        assert str(exc) == "missing required field"


class TestToolExecutionError:
    """Test ToolExecutionError exception."""

    def test_is_agent_base_error_subclass(self):
        """ToolExecutionError inherits from AgentBaseError."""
        assert issubclass(ToolExecutionError, AgentBaseError)

    def test_stores_tool_name_attribute(self):
        """Stores tool_name attribute."""
        exc = ToolExecutionError("file_search", "tool failed")
        assert exc.tool_name == "file_search"

    def test_message_includes_tool_name(self):
        """Message includes tool name in formatted string."""
        exc = ToolExecutionError("search_tool", "timeout occurred")
        assert str(exc) == "Tool 'search_tool' failed: timeout occurred"

    def test_can_catch_as_agent_base_error(self):
        """Can catch ToolExecutionError as AgentBaseError."""
        with pytest.raises(AgentBaseError):
            raise ToolExecutionError("test_tool", "error")


class TestSemanticIndexError:
    """Test SemanticIndexError exception."""

    def test_is_agent_base_error_subclass(self):
        """SemanticIndexError inherits from AgentBaseError."""
        assert issubclass(SemanticIndexError, AgentBaseError)

    def test_can_raise_and_catch(self):
        """Can raise and catch SemanticIndexError."""
        with pytest.raises(SemanticIndexError):
            raise SemanticIndexError("indexing failed")

    def test_message_preserved(self):
        """Exception message is preserved."""
        exc = SemanticIndexError("corrupted index")
        assert str(exc) == "corrupted index"


class TestExceptionHierarchy:
    """Test the exception hierarchy relationships."""

    def test_all_exceptions_inherit_from_base(self):
        """All custom exceptions inherit from AgentBaseError."""
        exception_classes = [
            FileOperationError,
            SecurityViolationError,
            ConfigurationError,
            ToolExecutionError,
            SemanticIndexError,
        ]

        for exc_class in exception_classes:
            assert issubclass(exc_class, AgentBaseError)
            assert issubclass(exc_class, Exception)

    def test_can_catch_all_with_base(self):
        """Can catch all custom exceptions with AgentBaseError."""
        exception_instances = [
            FileOperationError("test"),
            SecurityViolationError("test"),
            ConfigurationError("test"),
            ToolExecutionError("tool", "test"),
            SemanticIndexError("test"),
        ]

        for exc in exception_instances:
            with pytest.raises(AgentBaseError):
                raise exc

    def test_catching_specific_does_not_catch_others(self):
        """Catching specific exception does not catch unrelated ones."""
        # FileOperationError should not be caught by ConfigurationError handler
        with pytest.raises(FileOperationError):
            try:
                raise FileOperationError("file error")
            except ConfigurationError:
                pass  # Should not reach here
            else:
                raise


class TestExceptionUsage:
    """Test practical usage patterns for exceptions."""

    def test_file_operation_error_with_path(self):
        """FileOperationError can be used with path context."""
        try:
            raise FileOperationError("cannot write file", path="/etc/protected.conf")
        except FileOperationError as exc:
            assert "cannot write" in str(exc)
            assert exc.path == "/etc/protected.conf"

    def test_tool_execution_error_context(self):
        """ToolExecutionError provides tool context."""
        try:
            raise ToolExecutionError("web_search", "rate limit exceeded")
        except ToolExecutionError as exc:
            assert exc.tool_name == "web_search"
            assert "rate limit" in str(exc)

    def test_exception_chaining(self):
        """Can chain exceptions using 'raise from'."""
        try:
            try:
                raise ValueError("original error")
            except ValueError as inner:
                raise ConfigurationError("config failed") from inner
        except ConfigurationError as exc:
            assert str(exc) == "config failed"
            assert isinstance(exc.__cause__, ValueError)

    def test_multiple_exception_types_in_handler(self):
        """Can handle multiple exception types in one handler."""
        def risky_operation(should_fail: str) -> None:
            if should_fail == "file":
                raise FileOperationError("file error")
            elif should_fail == "config":
                raise ConfigurationError("config error")
            elif should_fail == "security":
                raise SecurityViolationError("security error")

        for fail_type in ["file", "config", "security"]:
            with pytest.raises(AgentBaseError):
                risky_operation(fail_type)
