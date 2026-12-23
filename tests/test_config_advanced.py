"""Tests for config.py advanced functions.

Covers _store_secret, _load_env_file, _validate_settings.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agent_core.config import (
    AgentSettings,
    _load_env_file,
    _store_secret,
    _validate_settings,
)
from agent_core.exceptions import ConfigurationError


class TestStoreSecret:
    """Tests for _store_secret() function."""

    def test_successful_secret_retrieval(self):
        """Successfully retrieves a secret from the secure store."""
        with patch("agent_core.security.secrets.get_secret") as mock_get:
            mock_get.return_value = "secret-value"

            result = _store_secret("TEST_SECRET")

            assert result == "secret-value"
            mock_get.assert_called_once_with("TEST_SECRET", "")

    def test_empty_string_when_no_secret_found(self):
        """Returns empty string when secret doesn't exist."""
        with patch("agent_core.security.secrets.get_secret") as mock_get:
            mock_get.return_value = ""

            result = _store_secret("NONEXISTENT_SECRET")

            assert result == ""

    def test_exception_returns_empty_string(self):
        """Returns empty string when secret store raises an exception."""
        with patch("agent_core.security.secrets.get_secret") as mock_get:
            mock_get.side_effect = Exception("Keyring unavailable")

            result = _store_secret("TEST_SECRET")

            assert result == ""

    def test_import_error_returns_empty_string(self):
        """Returns empty string when secrets module cannot be imported."""
        with patch.dict("sys.modules", {"agent_core.security.secrets": None}):
            result = _store_secret("TEST_SECRET")
            assert result == ""


class TestLoadEnvFile:
    """Tests for _load_env_file() function."""

    def test_load_valid_env_file(self, tmp_path: Path):
        """Loads a valid .env file and returns dictionary."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "API_KEY=abc123\n"
            "DEBUG=true\n"
            "PORT=8080\n"
        )

        result = _load_env_file(env_file)

        assert result == {
            "API_KEY": "abc123",
            "DEBUG": "true",
            "PORT": "8080",
        }

    def test_ignores_comments(self, tmp_path: Path):
        """Ignores lines starting with #."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "# This is a comment\n"
            "API_KEY=abc123\n"
            "# Another comment\n"
            "DEBUG=true\n"
        )

        result = _load_env_file(env_file)

        assert result == {"API_KEY": "abc123", "DEBUG": "true"}

    def test_ignores_empty_lines(self, tmp_path: Path):
        """Ignores empty lines."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "API_KEY=abc123\n"
            "\n"
            "DEBUG=true\n"
            "\n\n"
            "PORT=8080\n"
        )

        result = _load_env_file(env_file)

        assert len(result) == 3

    def test_strips_whitespace(self, tmp_path: Path):
        """Strips whitespace from keys and values."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "  API_KEY  =  abc123  \n"
            "DEBUG=true\n"
        )

        result = _load_env_file(env_file)

        assert result == {"API_KEY": "abc123", "DEBUG": "true"}

    def test_strips_quotes_from_values(self, tmp_path: Path):
        """Strips surrounding quotes from values."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            'API_KEY="abc123"\n'
            "DEBUG='true'\n"
            "PORT=8080\n"
        )

        result = _load_env_file(env_file)

        assert result == {
            "API_KEY": "abc123",
            "DEBUG": "true",
            "PORT": "8080",
        }

    def test_handles_values_with_equals_sign(self, tmp_path: Path):
        """Handles values that contain = signs."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "API_KEY=abc=123=xyz\n"
            "DEBUG=true\n"
        )

        result = _load_env_file(env_file)

        assert result == {"API_KEY": "abc=123=xyz", "DEBUG": "true"}

    def test_nonexistent_file_returns_empty_dict(self, tmp_path: Path):
        """Returns empty dict when file doesn't exist."""
        nonexistent = tmp_path / "nonexistent.env"

        result = _load_env_file(nonexistent)

        assert result == {}

    def test_unreadable_file_logs_warning(self, tmp_path: Path, caplog):
        """Logs warning when file cannot be read."""
        env_file = tmp_path / ".env"
        env_file.write_text("API_KEY=abc123\n")

        # Make file unreadable (simulate with mock)
        with patch("builtins.open", side_effect=OSError("Permission denied")):
            with caplog.at_level("WARNING"):
                result = _load_env_file(env_file)

        assert result == {}
        assert "Failed to read .env file" in caplog.text

    def test_auto_search_for_env_file(self, tmp_path: Path, monkeypatch):
        """Automatically searches for .env file when path is None."""
        # Create .env in a parent directory
        env_file = tmp_path / ".env"
        env_file.write_text("API_KEY=abc123\n")

        # Change to subdirectory
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        monkeypatch.chdir(subdir)

        result = _load_env_file(None)

        assert result == {"API_KEY": "abc123"}

    def test_empty_key_ignored(self, tmp_path: Path):
        """Ignores lines with empty keys."""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "=value_without_key\n"
            "API_KEY=abc123\n"
        )

        result = _load_env_file(env_file)

        assert result == {"API_KEY": "abc123"}


class TestValidateSettings:
    """Tests for _validate_settings() function."""

    @pytest.fixture
    def valid_settings(self, tmp_path: Path) -> AgentSettings:
        """Create a valid settings object."""
        return AgentSettings(
            workspace_root=tmp_path,
            llm_provider="lmstudio",
            llm_providers=("lmstudio",),
            max_concurrent_tools=4,
            jev_provider="",
            jev_samples=3,
            jev_max_tokens=1000,
            jev_timeout=30.0,
        )

    def test_valid_settings_pass(self, valid_settings: AgentSettings):
        """Valid settings pass validation without raising."""
        # Should not raise
        _validate_settings(valid_settings)

    def test_invalid_workspace_root_type_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when workspace_root is not a Path (on init)."""
        with pytest.raises(ConfigurationError, match="workspace_root must be a Path"):
            AgentSettings(
                workspace_root="not_a_path",  # type: ignore
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_nonexistent_workspace_root_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when workspace_root doesn't exist (on init)."""
        nonexistent = tmp_path / "nonexistent"

        with pytest.raises(ConfigurationError, match="Workspace root does not exist"):
            AgentSettings(
                workspace_root=nonexistent,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_invalid_max_concurrent_tools_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when max_concurrent_tools <= 0."""
        with pytest.raises(
            ConfigurationError, match="max_concurrent_tools must be positive"
        ):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=0,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_invalid_jev_provider_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when jev_provider is invalid (on init)."""
        with pytest.raises(ConfigurationError, match="jev_provider must be one of"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="invalid_provider",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_invalid_jev_samples_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when jev_samples <= 0 (on init)."""
        with pytest.raises(ConfigurationError, match="jev_samples must be positive"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=0,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_invalid_jev_max_tokens_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when jev_max_tokens <= 0 (on init)."""
        with pytest.raises(ConfigurationError, match="jev_max_tokens must be positive"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=0,
                jev_timeout=30.0,
            )

    def test_invalid_jev_timeout_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when jev_timeout <= 0 (on init)."""
        with pytest.raises(ConfigurationError, match="jev_timeout must be positive"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=0.0,
            )

    def test_invalid_llm_provider_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when llm_provider is invalid (on init)."""
        with pytest.raises(ConfigurationError, match="llm_provider must be one of"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="invalid_provider",
                llm_providers=("lmstudio",),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_invalid_llm_providers_chain_raises_on_init(self, tmp_path: Path):
        """Raises ConfigurationError when llm_providers has invalid provider."""
        with pytest.raises(
            ConfigurationError, match="llm_providers must contain only"
        ):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("lmstudio", "invalid_provider"),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_llm_provider_must_match_first_chain_entry_raises_on_init(
        self, tmp_path: Path
    ):
        """Raises ConfigurationError when llm_provider doesn't match chain."""
        with pytest.raises(ConfigurationError, match="must match the first"):
            AgentSettings(
                workspace_root=tmp_path,
                llm_provider="lmstudio",
                llm_providers=("opencode", "lmstudio"),
                max_concurrent_tools=4,
                jev_provider="",
                jev_samples=3,
                jev_max_tokens=1000,
                jev_timeout=30.0,
            )

    def test_cheapest_cloud_keyword_allowed(self, tmp_path: Path):
        """Allows 'cheapest-cloud' keyword in llm_providers."""
        # Should not raise
        settings = AgentSettings(
            workspace_root=tmp_path,
            llm_provider="opencode",
            llm_providers=("cheapest-cloud",),
            max_concurrent_tools=4,
            jev_provider="",
            jev_samples=3,
            jev_max_tokens=1000,
            jev_timeout=30.0,
        )
        _validate_settings(settings)

    def test_provider_with_model_suffix_allowed(self, tmp_path: Path):
        """Allows provider:model format in llm_providers."""
        # Should not raise
        settings = AgentSettings(
            workspace_root=tmp_path,
            llm_provider="opencode",
            llm_providers=("opencode:go-model",),
            max_concurrent_tools=4,
            jev_provider="",
            jev_samples=3,
            jev_max_tokens=1000,
            jev_timeout=30.0,
        )
        _validate_settings(settings)
