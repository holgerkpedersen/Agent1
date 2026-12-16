"""Characterization tests for config.py.

Tests the configuration module: settings loading, validation, and environment parsing.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from agent_core.config import (
    DEFAULT_LMSTUDIO_PORT,
    AgentDisplayMode,
    AgentSettings,
    _chain_entry_provider,
    _parse_bool,
    _parse_display_mode,
    _parse_float,
    _parse_int,
    _parse_provider_chain,
    lmstudio_base_url,
    lmstudio_port,
)


class TestLmStudioPort:
    """Test LM Studio port resolution."""

    def test_default_port(self):
        """Returns default port when env var not set."""
        with patch.dict(os.environ, {}, clear=True):
            assert lmstudio_port() == DEFAULT_LMSTUDIO_PORT

    def test_custom_port_from_env(self):
        """Reads custom port from LMSTUDIO_PORT env var."""
        with patch.dict(os.environ, {"LMSTUDIO_PORT": "5678"}):
            assert lmstudio_port() == 5678

    def test_invalid_port_uses_default(self):
        """Invalid port value falls back to default."""
        with patch.dict(os.environ, {"LMSTUDIO_PORT": "not_a_number"}):
            assert lmstudio_port() == DEFAULT_LMSTUDIO_PORT

    def test_whitespace_stripped(self):
        """Whitespace is stripped from port value."""
        with patch.dict(os.environ, {"LMSTUDIO_PORT": "  1235  "}):
            assert lmstudio_port() == 1235


class TestLmStudioBaseUrl:
    """Test LM Studio base URL resolution."""

    def test_default_url(self):
        """Returns default URL when no env vars set."""
        with patch.dict(os.environ, {}, clear=True):
            url = lmstudio_base_url()
            assert "http://localhost:" in url
            assert "/v1" in url

    def test_custom_url_override(self):
        """LMSTUDIO_URL overrides port-based URL."""
        with patch.dict(os.environ, {"LMSTUDIO_URL": "http://custom:9999/v1"}):
            url = lmstudio_base_url()
            assert url == "http://custom:9999/v1"

    def test_trailing_slash_stripped(self):
        """Trailing slash is stripped from custom URL."""
        with patch.dict(os.environ, {"LMSTUDIO_URL": "http://custom:9999/v1/"}):
            url = lmstudio_base_url()
            assert url == "http://custom:9999/v1"

    def test_port_based_url(self):
        """Port-based URL is constructed correctly."""
        with patch.dict(os.environ, {"LMSTUDIO_PORT": "4321"}, clear=True):
            url = lmstudio_base_url()
            assert "4321" in url


class TestAgentDisplayMode:
    """Test AgentDisplayMode enum."""

    def test_verbose_mode(self):
        """VERBOSE mode exists and has correct value."""
        assert AgentDisplayMode.VERBOSE.value == "verbose"

    def test_normal_mode(self):
        """NORMAL mode exists and has correct value."""
        assert AgentDisplayMode.NORMAL.value == "normal"

    def test_clean_mode(self):
        """CLEAN mode exists and has correct value."""
        assert AgentDisplayMode.CLEAN.value == "clean"

    def test_quiet_mode(self):
        """QUIET mode exists and has correct value."""
        assert AgentDisplayMode.QUIET.value == "quiet"

    def test_intent_mode(self):
        """INTENT mode exists and has correct value."""
        assert AgentDisplayMode.INTENT.value == "intent"


class TestParseInt:
    """Test _parse_int helper function."""

    def test_none_returns_default(self):
        """None returns default value."""
        assert _parse_int(None, 42) == 42

    def test_valid_integer(self):
        """Valid integer string is parsed correctly."""
        assert _parse_int("123", 0) == 123

    def test_invalid_integer_returns_default(self):
        """Invalid integer returns default."""
        assert _parse_int("not_a_number", 99) == 99

    def test_whitespace_stripped(self):
        """Whitespace is stripped from value."""
        assert _parse_int("  456  ", 0) == 456


class TestParseFloat:
    """Test _parse_float helper function."""

    def test_none_returns_default(self):
        """None returns default value."""
        assert _parse_float(None, 3.14) == 3.14

    def test_valid_float(self):
        """Valid float string is parsed correctly."""
        assert _parse_float("2.71", 0.0) == 2.71

    def test_invalid_float_returns_default(self):
        """Invalid float returns default."""
        assert _parse_float("not_a_float", 1.5) == 1.5

    def test_whitespace_stripped(self):
        """Whitespace is stripped from value."""
        assert _parse_float("  3.14  ", 0.0) == 3.14


class TestParseBool:
    """Test _parse_bool helper function."""

    def test_none_returns_default_false(self):
        """None returns False by default."""
        assert _parse_bool(None) is False

    def test_none_returns_custom_default(self):
        """None returns custom default when provided."""
        assert _parse_bool(None, True) is True

    def test_true_values(self):
        """Various true spellings are recognized."""
        for value in ["1", "true", "yes", "on", "TRUE", "Yes", "ON"]:
            assert _parse_bool(value) is True

    def test_false_values(self):
        """Various false spellings are recognized."""
        for value in ["0", "false", "no", "off", "FALSE", "No", "OFF"]:
            assert _parse_bool(value) is False

    def test_invalid_value_returns_default(self):
        """Invalid boolean returns default."""
        assert _parse_bool("maybe", True) is True
        assert _parse_bool("maybe", False) is False


class TestParseDisplayMode:
    """Test _parse_display_mode helper function."""

    def test_none_returns_default(self):
        """None returns VERBOSE by default."""
        result = _parse_display_mode(None)
        assert result == AgentDisplayMode.VERBOSE

    def test_valid_modes(self):
        """Valid display modes are parsed correctly."""
        for mode in ["verbose", "normal", "clean", "quiet", "intent"]:
            result = _parse_display_mode(mode)
            assert result.value == mode

    def test_case_insensitive(self):
        """Display mode parsing is case-insensitive."""
        assert _parse_display_mode("VERBOSE") == AgentDisplayMode.VERBOSE
        assert _parse_display_mode("Normal") == AgentDisplayMode.NORMAL

    def test_invalid_mode_returns_default(self):
        """Invalid display mode returns default."""
        result = _parse_display_mode("invalid_mode", AgentDisplayMode.QUIET)
        assert result == AgentDisplayMode.QUIET


class TestParseProviderChain:
    """Test _parse_provider_chain helper function."""

    def test_none_returns_default(self):
        """None returns ('lmstudio',) tuple."""
        assert _parse_provider_chain(None) == ("lmstudio",)

    def test_empty_string_returns_default(self):
        """Empty string returns ('lmstudio',) tuple."""
        assert _parse_provider_chain("") == ("lmstudio",)

    def test_single_provider(self):
        """Single provider is parsed correctly."""
        assert _parse_provider_chain("opencode") == ("opencode",)

    def test_multiple_providers(self):
        """Multiple providers are parsed into tuple."""
        result = _parse_provider_chain("lmstudio,opencode")
        assert result == ("lmstudio", "opencode")

    def test_whitespace_stripped(self):
        """Whitespace is stripped from each provider."""
        result = _parse_provider_chain("  lmstudio  ,  opencode  ")
        assert result == ("lmstudio", "opencode")

    def test_empty_entries_dropped(self):
        """Empty entries are dropped."""
        result = _parse_provider_chain("lmstudio,,opencode,")
        assert result == ("lmstudio", "opencode")

    def test_lowercase_normalized(self):
        """Provider names are lowercased."""
        result = _parse_provider_chain("LMStudio,OpenCode")
        assert result == ("lmstudio", "opencode")


class TestChainEntryProvider:
    """Test _chain_entry_provider helper function."""

    def test_simple_provider(self):
        """Simple provider name is returned as-is."""
        assert _chain_entry_provider("lmstudio") == "lmstudio"

    def test_provider_with_model(self):
        """Provider:model returns just the provider part."""
        assert _chain_entry_provider("opencode:some-model") == "opencode"

    def test_cheapest_cloud_keyword(self):
        """cheapest-cloud keyword maps to opencode."""
        assert _chain_entry_provider("cheapest-cloud") == "opencode"


class TestAgentSettings:
    """Test AgentSettings dataclass."""

    def test_default_construction(self):
        """Default construction works with sensible defaults."""
        settings = AgentSettings()
        assert settings.max_concurrent_tools == 5
        assert settings.llm_provider in ("lmstudio", "opencode", "llama")

    def test_custom_values(self):
        """Custom values can be set."""
        settings = AgentSettings(
            max_concurrent_tools=10,
            llm_provider="opencode",
            llm_providers=("opencode",),  # Must match first entry in chain
        )
        assert settings.max_concurrent_tools == 10
        assert settings.llm_provider == "opencode"

    def test_frozen_dataclass(self):
        """AgentSettings is frozen (immutable)."""
        settings = AgentSettings()
        with pytest.raises(Exception):  # FrozenInstanceError
            settings.max_concurrent_tools = 99


class TestConfigIntegration:
    """Integration tests for config module."""

    def test_env_var_precedence(self):
        """Environment variables take precedence over defaults."""
        with patch.dict(os.environ, {"AGENT_MAX_CONCURRENT_TOOLS": "20"}):
            # Note: This tests the parsing logic, not full load_agent_settings
            # which requires more setup
            assert _parse_int("20", 5) == 20

    def test_display_mode_from_env(self):
        """Display mode can be set from environment."""
        with patch.dict(os.environ, {"AGENT_DISPLAY_MODE": "quiet"}):
            mode = _parse_display_mode(os.environ.get("AGENT_DISPLAY_MODE"))
            assert mode == AgentDisplayMode.QUIET

    def test_provider_chain_from_env(self):
        """Provider chain can be set from environment."""
        with patch.dict(os.environ, {"AGENT_LLM_PROVIDERS": "lmstudio,opencode"}):
            chain = _parse_provider_chain(os.environ.get("AGENT_LLM_PROVIDERS"))
            assert chain == ("lmstudio", "opencode")
