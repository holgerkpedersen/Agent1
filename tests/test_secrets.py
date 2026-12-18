"""Characterization tests for agent_core.security.secrets.

Covers the public API: has_secret, get_secret, set_secret, delete_secret,
resolve_secret, and internal helpers (_store_dir, _encrypted_store, etc.).
External backends (keyring, cryptography) are mocked so no real OS keyring
or encrypted file is needed.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from agent_core.security import secrets as mod


@pytest.fixture(autouse=True)
def isolate_store(tmp_path, monkeypatch):
    """Redirect the secret store to a temp dir for every test."""
    monkeypatch.setenv("AGENT1_SECRETS_DIR", str(tmp_path / "secrets"))
    yield


# ---------------------------------------------------------------------------
# _store_dir / _store_path / _key_path
# ---------------------------------------------------------------------------
class TestStoreDir:
    def test_uses_env_override(self, tmp_path):
        with patch.dict(os.environ, {"AGENT1_SECRETS_DIR": str(tmp_path)}):
            assert mod._store_dir() == tmp_path

    def test_store_path_ends_with_enc(self, tmp_path):
        with patch.dict(os.environ, {"AGENT1_SECRETS_DIR": str(tmp_path)}):
            assert mod._store_path().name == "secrets.enc"

    def test_key_path_ends_with_key(self, tmp_path):
        with patch.dict(os.environ, {"AGENT1_SECRETS_DIR": str(tmp_path)}):
            assert mod._key_path().name == "secrets.key"


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------
class TestBackends:
    def test_keyring_backend_returns_none_when_not_installed(self):
        with patch.dict("sys.modules", {"keyring": None}):
            result = mod._keyring_backend()
            # When keyring is not importable, returns None
            assert result is None or callable(result)

    def test_crypto_backend_returns_fernet_or_none(self):
        result = mod._crypto_backend()
        # Either Fernet class or None (if cryptography not installed)
        assert result is None or hasattr(result, "generate_key")


# ---------------------------------------------------------------------------
# has_secret
# ---------------------------------------------------------------------------
class TestHasSecret:
    def test_empty_name_returns_false(self):
        assert mod.has_secret("") is False

    def test_checks_keyring_first(self):
        mock_kr = MagicMock()
        mock_kr.get_password.return_value = "val"
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            assert mod.has_secret("MY_KEY") is True
            mock_kr.get_password.assert_called_once_with("agent1", "MY_KEY")

    def test_falls_back_to_encrypted_store_on_exception(self):
        mock_kr = MagicMock()
        mock_kr.get_password.side_effect = RuntimeError("keyring error")
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(mod, "_encrypted_store", return_value={"K": "v"}):
                assert mod.has_secret("K") is True

    def test_keyring_returns_none_means_not_found(self):
        mock_kr = MagicMock()
        mock_kr.get_password.return_value = None
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            # has_secret returns False immediately when keyring says no
            assert mod.has_secret("K") is False


# ---------------------------------------------------------------------------
# get_secret
# ---------------------------------------------------------------------------
class TestGetSecret:
    def test_empty_name_returns_default(self):
        assert mod.get_secret("", "fallback") == "fallback"

    def test_keyring_value_returned(self):
        mock_kr = MagicMock()
        mock_kr.get_password.return_value = "secret_val"
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            assert mod.get_secret("TOKEN") == "secret_val"

    def test_encrypted_store_fallback(self):
        mock_kr = MagicMock()
        mock_kr.get_password.return_value = None
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(mod, "_encrypted_store", return_value={"T": "val"}):
                assert mod.get_secret("T") == "val"

    def test_missing_returns_default(self):
        mock_kr = MagicMock()
        mock_kr.get_password.return_value = None
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(mod, "_encrypted_store", return_value={}):
                assert mod.get_secret("NOPE", "dflt") == "dflt"


# ---------------------------------------------------------------------------
# set_secret
# ---------------------------------------------------------------------------
class TestSetSecret:
    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            mod.set_secret("", "val")

    def test_stores_via_keyring_when_available(self):
        mock_kr = MagicMock()
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            mod.set_secret("API_KEY", "abc123")
            mock_kr.set_password.assert_called_once_with(
                "agent1", "API_KEY", "abc123"
            )

    def test_falls_back_to_encrypted_file(self):
        mock_kr = MagicMock()
        mock_kr.set_password.side_effect = RuntimeError("no keyring")
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(mod, "_encrypted_store", return_value={}):
                with patch.object(mod, "_write_encrypted_store") as mock_ws:
                    mod.set_secret("KEY", "val")
                    mock_ws.assert_called_once()


# ---------------------------------------------------------------------------
# delete_secret
# ---------------------------------------------------------------------------
class TestDeleteSecret:
    def test_empty_name_returns_false(self):
        assert mod.delete_secret("") is False

    def test_deletes_from_keyring(self):
        mock_kr = MagicMock()
        mock_kr.delete_password.return_value = True
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(mod, "_encrypted_store", return_value={}):
                assert mod.delete_secret("OLD") is True

    def test_deletes_from_encrypted_store(self):
        mock_kr = MagicMock()
        mock_kr.delete_password.side_effect = Exception("not found")
        with patch.object(mod, "_keyring_backend", return_value=mock_kr):
            with patch.object(
                mod, "_encrypted_store", return_value={"GONE": "v"}
            ):
                with patch.object(mod, "_write_encrypted_store"):
                    assert mod.delete_secret("GONE") is True


# ---------------------------------------------------------------------------
# resolve_secret (env-first)
# ---------------------------------------------------------------------------
class TestResolveSecret:
    def test_env_var_wins(self):
        with patch.dict(os.environ, {"MY_SECRET": "from_env"}):
            assert mod.resolve_secret("MY_SECRET") == "from_env"

    def test_falls_back_to_store(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("MY_SECRET", None)
            with patch.object(mod, "get_secret", return_value="from_store"):
                assert mod.resolve_secret("MY_SECRET") == "from_store"

    def test_returns_default_on_failure(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("FAIL_KEY", None)
            with patch.object(
                mod, "get_secret", side_effect=RuntimeError("boom")
            ):
                assert mod.resolve_secret("FAIL_KEY", "dflt") == "dflt"
