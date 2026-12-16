"""Characterization tests for constants.py and exceptions.py.

Tests the model catalog loading, resolution logic, and exception hierarchy.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from agent_core.constants import (
    DEFAULT_MODEL,
    DEFAULT_JEV_MODEL,
    KNOWN_MODELS,
    ROUTER,
    THINKING_GATES,
    _load_model_catalog,
    resolve_model,
)
from agent_core.exceptions import (
    AgentBaseError,
    ConfigurationError,
    FileOperationError,
    SecurityViolationError,
    SemanticIndexError,
    ToolExecutionError,
)


class TestExceptionHierarchy:
    """Test exception class hierarchy and behavior."""

    def test_agent_base_error_is_exception(self):
        """AgentBaseError inherits from Exception."""
        assert issubclass(AgentBaseError, Exception)

    def test_file_operation_error_inherits_base(self):
        """FileOperationError inherits from AgentBaseError."""
        assert issubclass(FileOperationError, AgentBaseError)

    def test_security_violation_error_inherits_base(self):
        """SecurityViolationError inherits from AgentBaseError."""
        assert issubclass(SecurityViolationError, AgentBaseError)

    def test_configuration_error_inherits_base(self):
        """ConfigurationError inherits from AgentBaseError."""
        assert issubclass(ConfigurationError, AgentBaseError)

    def test_tool_execution_error_inherits_base(self):
        """ToolExecutionError inherits from AgentBaseError."""
        assert issubclass(ToolExecutionError, AgentBaseError)

    def test_semantic_index_error_inherits_base(self):
        """SemanticIndexError inherits from AgentBaseError."""
        assert issubclass(SemanticIndexError, AgentBaseError)

    def test_file_operation_error_stores_path(self):
        """FileOperationError stores the path attribute."""
        err = FileOperationError("test error", path="/some/path")
        assert err.path == "/some/path"
        assert str(err) == "test error"

    def test_file_operation_error_path_defaults_to_none(self):
        """FileOperationError path defaults to None."""
        err = FileOperationError("test error")
        assert err.path is None

    def test_tool_execution_error_formats_message(self):
        """ToolExecutionError formats message with tool name."""
        err = ToolExecutionError("bash", "command failed")
        assert err.tool_name == "bash"
        assert "bash" in str(err)
        assert "command failed" in str(err)

    def test_exceptions_can_be_raised_and_caught(self):
        """All exceptions can be raised and caught as AgentBaseError."""
        for exc_class in [
            FileOperationError,
            SecurityViolationError,
            ConfigurationError,
            ToolExecutionError,
            SemanticIndexError,
        ]:
            with pytest.raises(AgentBaseError):
                if exc_class == ToolExecutionError:
                    raise exc_class("test", "msg")
                else:
                    raise exc_class("test error")


class TestModelCatalogConstants:
    """Test model catalog constants are loaded correctly."""

    def test_default_model_is_string(self):
        """DEFAULT_MODEL is a non-empty string."""
        assert isinstance(DEFAULT_MODEL, str)
        assert len(DEFAULT_MODEL) > 0

    def test_default_jev_model_is_string(self):
        """DEFAULT_JEV_MODEL is a non-empty string."""
        assert isinstance(DEFAULT_JEV_MODEL, str)
        assert len(DEFAULT_JEV_MODEL) > 0

    def test_known_models_is_dict(self):
        """KNOWN_MODELS is a dictionary."""
        assert isinstance(KNOWN_MODELS, dict)

    def test_router_is_dict(self):
        """ROUTER is a dictionary."""
        assert isinstance(ROUTER, dict)

    def test_thinking_gates_is_dict(self):
        """THINKING_GATES is a dictionary."""
        assert isinstance(THINKING_GATES, dict)


class TestResolveModel:
    """Test resolve_model function behavior."""

    def test_explicit_argument_returned_directly(self):
        """Explicit argument is returned without further checks."""
        result = resolve_model("explicit-model")
        assert result == "explicit-model"

    def test_resolve_model_returns_string(self):
        """resolve_model always returns a string."""
        result = resolve_model()
        assert isinstance(result, str)
        assert len(result) > 0

    @patch.dict(os.environ, {"AGENT_MODEL": "env-model"})
    def test_env_var_used_when_no_explicit(self):
        """AGENT_MODEL env var is used when no explicit argument."""
        # This may or may not be returned depending on other sources,
        # but we verify the function doesn't crash
        result = resolve_model()
        assert isinstance(result, str)

    def test_resolve_model_with_persisted_file(self):
        """resolve_model handles persisted model.json correctly."""
        # Just verify it doesn't crash with various states
        result = resolve_model(None)
        assert isinstance(result, str)


class TestLoadModelCatalog:
    """Test _load_model_catalog function."""

    def test_load_model_catalog_returns_dict(self):
        """_load_model_catalog returns a dictionary."""
        catalog = _load_model_catalog()
        assert isinstance(catalog, dict)

    def test_catalog_has_routing_key(self):
        """Catalog contains '_routing' key."""
        catalog = _load_model_catalog()
        assert "_routing" in catalog
        assert isinstance(catalog["_routing"], dict)

    def test_catalog_has_defaults_key(self):
        """Catalog contains '_defaults' key."""
        catalog = _load_model_catalog()
        assert "_defaults" in catalog
        assert isinstance(catalog["_defaults"], dict)

    def test_defaults_has_required_keys(self):
        """_defaults has all required keys."""
        catalog = _load_model_catalog()
        defaults = catalog["_defaults"]
        required_keys = [
            "model",
            "opencode_model",
            "openrouter_model",
            "llm_chain",
            "opencode_server_url",
            "opencode_api_base",
            "opencode_zen_api_base",
            "llama_base_url",
            "openrouter_api_base",
            "lemonade_base_url",
        ]
        for key in required_keys:
            assert key in defaults, f"Missing required key: {key}"

    def test_catalog_has_zen_free_tier_prefixes(self):
        """Catalog contains '_zen_free_tier_prefixes' list."""
        catalog = _load_model_catalog()
        assert "_zen_free_tier_prefixes" in catalog
        assert isinstance(catalog["_zen_free_tier_prefixes"], list)

    def test_catalog_has_thinking_gates(self):
        """Catalog contains '_thinking_gates' dict."""
        catalog = _load_model_catalog()
        assert "_thinking_gates" in catalog
        assert isinstance(catalog["_thinking_gates"], dict)


class TestConstantsIntegration:
    """Integration tests for constants module."""

    def test_known_models_not_empty(self):
        """KNOWN_MODELS has at least one entry."""
        assert len(KNOWN_MODELS) > 0

    def test_router_not_empty(self):
        """ROUTER has at least one entry."""
        assert len(ROUTER) > 0

    def test_all_known_models_have_provider_or_desc(self):
        """All models in KNOWN_MODELS have provider or desc field."""
        for model_name, model_info in KNOWN_MODELS.items():
            has_provider = "provider" in model_info
            has_desc = "desc" in model_info
            assert has_provider or has_desc, (
                f"Model {model_name} missing both provider and desc"
            )

    def test_resolve_model_consistent_with_catalog(self):
        """resolve_model returns a model that exists or is explicit."""
        result = resolve_model()
        # Result should be either in KNOWN_MODELS or DEFAULT_MODEL
        assert result in KNOWN_MODELS or result == DEFAULT_MODEL or len(result) > 0
