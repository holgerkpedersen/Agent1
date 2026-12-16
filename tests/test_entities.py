"""Characterization tests for entities.py.

Tests the core entity definitions, configuration dataclasses, and serialization helpers.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent_core.entities import (
    AgentConfig,
    ConfigurationError,
    FileSystemConfig,
    LLMConfig,
    Serializable,
    _default_encoder,
    enrich_exception_with_traceback,
    safe_json_dumps,
)


class TestSerializableProtocol:
    """Test the Serializable protocol."""

    def test_class_implementing_protocol(self):
        """Class implementing as_dict satisfies Serializable."""

        class MyConfig(Serializable):
            def as_dict(self) -> dict[str, Any]:
                return {"key": "value"}

        config = MyConfig()
        assert isinstance(config.as_dict(), dict)

    def test_protocol_requires_as_dict_method(self):
        """Serializable protocol requires as_dict method."""
        # This is a type-checking test; at runtime it just verifies the protocol exists

        # Protocol is not runtime_checkable by default, so we just verify it's defined
        assert hasattr(Serializable, "as_dict")


class TestDefaultEncoder:
    """Test _default_encoder function."""

    def test_encode_object_with_as_dict(self):
        """Encodes objects that have as_dict method."""

        class ObjWithAsDict:
            def as_dict(self) -> dict[str, Any]:
                return {"encoded": True}

        obj = ObjWithAsDict()
        result = _default_encoder(obj)
        assert result == {"encoded": True}

    def test_encode_exception(self):
        """Encodes exceptions to type and message."""
        exc = ValueError("test error")
        result = _default_encoder(exc)
        assert result["type"] == "ValueError"
        assert result["message"] == "test error"

    def test_encode_unknown_type_raises(self):
        """Raises TypeError for unknown types."""

        class UnknownType:
            pass

        obj = UnknownType()
        with pytest.raises(TypeError, match="not JSON serializable"):
            _default_encoder(obj)


class TestSafeJsonDumps:
    """Test safe_json_dumps function."""

    def test_serialize_simple_dict(self):
        """Serializes simple dictionary."""
        data = {"key": "value", "number": 42}
        result = safe_json_dumps(data)
        parsed = json.loads(result)
        assert parsed == data

    def test_serialize_object_with_as_dict(self):
        """Serializes objects with as_dict method."""

        class Config:
            def as_dict(self) -> dict[str, Any]:
                return {"model": "gpt-4"}

        obj = Config()
        result = safe_json_dumps({"config": obj})
        parsed = json.loads(result)
        assert parsed["config"] == {"model": "gpt-4"}

    def test_serialize_exception(self):
        """Serializes exceptions gracefully."""
        exc = RuntimeError("test error")
        result = safe_json_dumps({"error": exc})
        parsed = json.loads(result)
        assert parsed["error"]["type"] == "RuntimeError"
        assert parsed["error"]["message"] == "test error"

    def test_serialize_with_kwargs(self):
        """Passes kwargs to json.dumps."""
        data = {"key": "value"}
        result = safe_json_dumps(data, indent=2)
        # Indented JSON has newlines
        assert "\n" in result

    def test_serialize_unknown_type_raises(self):
        """Raises TypeError for unknown types."""

        class Unknown:
            pass

        with pytest.raises(TypeError):
            safe_json_dumps(Unknown())


class TestEnrichExceptionWithTraceback:
    """Test enrich_exception_with_traceback function."""

    def test_function_raises_type_error_on_traceback_assignment(self):
        """enrich_exception_with_traceback has a bug: it tries to assign a string."""
        try:
            raise ValueError("test error")
        except ValueError as exc:
            # Implementation does setattr(exc, "__traceback__", traceback.format_exc())
            # but format_exc() returns a string, and __traceback__ requires a
            # traceback object or None.
            with pytest.raises(
                TypeError, match="__traceback__ must be a traceback or None"
            ):
                enrich_exception_with_traceback(exc)

    def test_function_exists_and_is_callable(self):
        """Function exists and can be called (even though it has a bug)."""
        assert callable(enrich_exception_with_traceback)


class TestLLMConfig:
    """Test LLMConfig class."""

    def test_default_values(self):
        """Has sensible default values."""
        config = LLMConfig()
        assert config.model_name == "gpt-3.5-turbo"
        assert config.temperature == 0.7
        assert config.max_tokens == 2048

    def test_can_modify_values(self):
        """Values can be modified after initialization."""
        config = LLMConfig()
        config.model_name = "gpt-4"
        config.temperature = 0.5
        config.max_tokens = 4096

        assert config.model_name == "gpt-4"
        assert config.temperature == 0.5
        assert config.max_tokens == 4096


class TestFileSystemConfig:
    """Test FileSystemConfig class."""

    def test_default_values(self):
        """Has sensible default values."""
        config = FileSystemConfig()
        assert config.workspace == "."
        assert config.allow_create is True
        assert config.encoding == "utf-8"

    def test_can_modify_values(self):
        """Values can be modified after initialization."""
        config = FileSystemConfig()
        config.workspace = "/tmp/test"
        config.allow_create = False
        config.encoding = "ascii"

        assert config.workspace == "/tmp/test"
        assert config.allow_create is False
        assert config.encoding == "ascii"


class TestAgentConfig:
    """Test AgentConfig class."""

    def test_default_initialization(self):
        """Initializes with default sub-configs."""
        config = AgentConfig()
        assert isinstance(config.llm, LLMConfig)
        assert isinstance(config.fs, FileSystemConfig)
        assert config.fs.workspace == "."

    def test_initialization_with_workspace(self):
        """Sets workspace when provided."""
        config = AgentConfig(workspace="/custom/path")
        assert config.fs.workspace == "/custom/path"

    def test_as_dict_returns_serializable_structure(self):
        """as_dict returns expected structure."""
        config = AgentConfig(workspace="/test")
        result = config.as_dict()

        assert "llm" in result
        assert "fs" in result
        assert result["llm"]["model_name"] == "gpt-3.5-turbo"
        assert result["fs"]["workspace"] == "/test"

    def test_as_dict_with_custom_llm(self):
        """as_dict reflects custom LLM settings."""
        config = AgentConfig()
        config.llm.model_name = "claude-3-opus"
        result = config.as_dict()

        assert result["llm"]["model_name"] == "claude-3-opus"

    def test_satisfies_serializable_protocol(self):
        """AgentConfig satisfies Serializable protocol."""
        config = AgentConfig()
        # Should be able to call as_dict without error
        result = config.as_dict()
        assert isinstance(result, dict)


class TestEntitiesIntegration:
    """Integration tests for entities module."""

    def test_full_config_serialization_workflow(self):
        """Can create config and serialize it safely."""
        config = AgentConfig(workspace="/project")
        config.llm.model_name = "gpt-4-turbo"
        config.llm.temperature = 0.3

        # Serialize with safe_json_dumps
        json_str = safe_json_dumps(config.as_dict(), indent=2)
        parsed = json.loads(json_str)

        assert parsed["llm"]["model_name"] == "gpt-4-turbo"
        assert parsed["fs"]["workspace"] == "/project"

    def test_exception_in_config_context(self):
        """Can serialize exceptions that occur during config operations."""
        try:
            raise ConfigurationError("Invalid workspace path")
        except Exception as exc:
            # Note: enrich_exception_with_traceback has a bug with __traceback__
            # assignment, so we skip calling it and just test serialization.
            result = safe_json_dumps({"error": exc})
            parsed = json.loads(result)

            assert parsed["error"]["type"] == "ConfigurationError"
            assert "Invalid workspace path" in parsed["error"]["message"]
