"""Characterization tests for agent_core.entities."""

from __future__ import annotations

import json
import pytest

from agent_core.entities import (
    AgentConfig,
    LLMConfig,
    FileSystemConfig,
    safe_json_dumps,
    enrich_exception_with_traceback,
    AgentError,
    ConfigurationError,
)


class TestLLMConfig:
    def test_defaults(self):
        cfg = LLMConfig()
        assert cfg.model_name == "gpt-3.5-turbo"
        assert cfg.temperature == 0.7
        assert cfg.max_tokens == 2048

    def test_mutate(self):
        cfg = LLMConfig()
        cfg.model_name = "custom-model"
        assert cfg.model_name == "custom-model"


class TestFileSystemConfig:
    def test_defaults(self):
        cfg = FileSystemConfig()
        assert cfg.workspace == "."
        assert cfg.allow_create is True
        assert cfg.encoding == "utf-8"


class TestAgentConfig:
    def test_creates_sub_configs(self):
        cfg = AgentConfig()
        assert isinstance(cfg.llm, LLMConfig)
        assert isinstance(cfg.fs, FileSystemConfig)

    def test_workspace_override(self):
        cfg = AgentConfig(workspace="/custom/path")
        assert cfg.fs.workspace == "/custom/path"

    def test_as_dict_structure(self):
        cfg = AgentConfig()
        d = cfg.as_dict()
        assert "llm" in d
        assert "fs" in d
        assert d["llm"]["model_name"] == "gpt-3.5-turbo"
        assert d["fs"]["workspace"] == "."

    def test_implements_serializable_protocol(self):
        cfg = AgentConfig()
        assert hasattr(cfg, "as_dict")


class TestSafeJsonDumps:
    def test_basic_dict(self):
        result = safe_json_dumps({"key": "value"})
        parsed = json.loads(result)
        assert parsed == {"key": "value"}

    def test_exception_serialization(self):
        exc = ValueError("test error")
        result = safe_json_dumps(exc)
        parsed = json.loads(result)
        assert parsed["type"] == "ValueError"
        assert parsed["message"] == "test error"

    def test_object_with_as_dict(self):
        class MockObj:
            def as_dict(self):
                return {"mock": True}

        result = safe_json_dumps(MockObj())
        parsed = json.loads(result)
        assert parsed == {"mock": True}

    def test_unserializable_raises_type_error(self):
        with pytest.raises(TypeError, match="not JSON serializable"):
            safe_json_dumps(object())


class TestEnrichExceptionWithTraceback:
    def test_attaches_traceback(self):
        try:
            raise ValueError("test")
        except ValueError as e:
            enrich_exception_with_traceback(e)
            assert hasattr(e, "_agent_trace")
            assert isinstance(e._agent_trace, str)


class TestReExportedExceptions:
    def test_agent_error_is_base(self):
        assert issubclass(ConfigurationError, AgentError)

    def test_all_exports_exist(self):
        from agent_core import entities
        for name in entities.__all__:
            assert hasattr(entities, name), f"{name} missing"
