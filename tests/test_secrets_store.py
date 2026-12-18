"""Characterization tests for agent_core.security.secrets.

Covers the tiered secret store: encrypted-file fallback (cryptography/Fernet),
keyring-first resolution, empty-name guards, corrupt-store resilience, and
environment-first ``resolve_secret`` used by config.py.

The store directory is redirected per-test via the AGENT1_SECRETS_DIR env var
so no real user secrets are touched.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from agent_core.security import secrets as sec


@pytest.fixture()
def store_dir(tmp_path, monkeypatch):
    """Redirect the secret store to a temp dir and clear keyring backend."""
    monkeypatch.setenv(sec._ENV_OVERRIDE, str(tmp_path / "secrets"))
    # Force the encrypted-file path: pretend keyring is not installed.
    monkeypatch.setattr(sec, "_keyring_backend", lambda: None)
    return tmp_path / "secrets"


@pytest.fixture()
def fake_keyring(monkeypatch):
    """Install a mock keyring backend and return it."""
    kr = MagicMock()
    kr.get_password.return_value = None
    monkeypatch.setattr(sec, "_keyring_backend", lambda: kr)
    return kr


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
class TestPaths:
    def test_store_dir_uses_env_override(self, store_dir, monkeypatch):
        assert sec._store_dir() == store_dir

    def test_store_path_is_secrets_enc(self, store_dir):
        assert sec._store_path() == store_dir / "secrets.enc"

    def test_key_path_is_secrets_key(self, store_dir):
        assert sec._key_path() == store_dir / "secrets.key"


# ---------------------------------------------------------------------------
# Key management
# ---------------------------------------------------------------------------
class TestKeyManagement:
    def test_load_or_create_key_creates_44_byte_key(self, store_dir):
        key = sec._load_or_create_key()
        assert len(key) == 44
        assert sec._key_path().exists()

    def test_load_or_create_key_is_stable(self, store_dir):
        key1 = sec._load_or_create_key()
        key2 = sec._load_or_create_key()
        assert key1 == key2

    def test_stale_key_regenerated(self, store_dir):
        store_dir.mkdir(parents=True, exist_ok=True)
        sec._key_path().write_bytes(b"too-short")
        key = sec._load_or_create_key()
        assert len(key) == 44


# ---------------------------------------------------------------------------
# Encrypted store round-trip
# ---------------------------------------------------------------------------
class TestEncryptedStore:
    def test_empty_when_no_file(self, store_dir):
        assert sec._encrypted_store() == {}

    def test_round_trip(self, store_dir):
        data = {"API_KEY": "abc123", "OTHER": "xyz"}
        sec._write_encrypted_store(data)
        assert sec._encrypted_store() == data

    def test_corrupt_file_returns_empty(self, store_dir):
        store_dir.mkdir(parents=True, exist_ok=True)
        sec._load_or_create_key()  # ensure key exists
        sec._store_path().write_bytes(b"not-a-valid-fernet-token")
        assert sec._encrypted_store() == {}

    def test_non_dict_payload_returns_empty(self, store_dir):
        from cryptography.fernet import Fernet

        fernet = Fernet(sec._load_or_create_key())
        token = fernet.encrypt(json.dumps(["not", "a", "dict"]).encode())
        sec._store_path().write_bytes(token)
        assert sec._encrypted_store() == {}


# ---------------------------------------------------------------------------
# Public API — encrypted-file path (no keyring)
# ---------------------------------------------------------------------------
class TestSecretsApiNoKeyring:
    def test_has_secret_false_when_absent(self, store_dir):
        assert sec.has_secret("MISSING") is False

    def test_set_and_get_round_trip(self, store_dir):
        sec.set_secret("TOKEN", "s3cret")
        assert sec.get_secret("TOKEN") == "s3cret"
        assert sec.has_secret("TOKEN") is True

    def test_get_missing_returns_default(self, store_dir):
        assert sec.get_secret("NOPE", default="fallback") == "fallback"

    def test_set_overwrites_existing(self, store_dir):
        sec.set_secret("K", "v1")
        sec.set_secret("K", "v2")
        assert sec.get_secret("K") == "v2"

    def test_delete_existing_returns_true(self, store_dir):
        sec.set_secret("GONE", "x")
        assert sec.delete_secret("GONE") is True
        assert sec.has_secret("GONE") is False

    def test_delete_missing_returns_false(self, store_dir):
        assert sec.delete_secret("NEVER") is False

    def test_empty_name_has_secret_false(self, store_dir):
        assert sec.has_secret("") is False

    def test_empty_name_get_returns_default(self, store_dir):
        assert sec.get_secret("", default="d") == "d"

    def test_empty_name_set_raises_value_error(self, store_dir):
        with pytest.raises(ValueError, match="must not be empty"):
            sec.set_secret("", "value")

    def test_empty_name_delete_false(self, store_dir):
        assert sec.delete_secret("") is False

    def test_store_file_is_not_plaintext(self, store_dir):
        sec.set_secret("KEY", "plaintext-value")
        raw = sec._store_path().read_bytes()
        assert b"plaintext-value" not in raw


# ---------------------------------------------------------------------------
# Public API — keyring path (mocked)
# ---------------------------------------------------------------------------
class TestSecretsApiWithKeyring:
    def test_set_prefers_keyring(self, store_dir, fake_keyring):
        sec.set_secret("NAME", "val")
        fake_keyring.set_password.assert_called_once_with("agent1", "NAME", "val")

    def test_get_reads_keyring_first(self, store_dir, fake_keyring):
        fake_keyring.get_password.return_value = "from-keyring"
        assert sec.get_secret("NAME") == "from-keyring"

    def test_get_falls_back_to_encrypted_file(self, store_dir, fake_keyring):
        # Write directly to the encrypted store (bypassing keyring)
        sec._write_encrypted_store({"NAME": "from-file"})
        assert sec.get_secret("NAME") == "from-file"

    def test_has_secret_uses_keyring(self, store_dir, fake_keyring):
        fake_keyring.get_password.return_value = "present"
        assert sec.has_secret("NAME") is True
        fake_keyring.get_password.return_value = None
        assert sec.has_secret("NAME") is False

    def test_keyring_failure_falls_back_to_file(self, store_dir, fake_keyring):
        sec._write_encrypted_store({"NAME": "file-value"})
        fake_keyring.get_password.side_effect = RuntimeError("keyring broken")
        assert sec.get_secret("NAME") == "file-value"

    def test_set_keyring_failure_falls_back_to_file(self, store_dir, fake_keyring):
        fake_keyring.set_password.side_effect = RuntimeError("keyring broken")
        sec.set_secret("NAME", "fallback-val")
        assert sec._encrypted_store().get("NAME") == "fallback-val"

    def test_delete_removes_from_both_stores(self, store_dir, fake_keyring):
        sec._write_encrypted_store({"NAME": "x"})
        fake_keyring.delete_password.return_value = True
        assert sec.delete_secret("NAME") is True
        assert "NAME" not in sec._encrypted_store()

    def test_delete_keyring_none_return_coerced(self, store_dir, fake_keyring):
        # Some backends return None instead of a bool
        fake_keyring.delete_password.return_value = None
        assert sec.delete_secret("ABSENT") is False


# ---------------------------------------------------------------------------
# resolve_secret — environment-first resolution
# ---------------------------------------------------------------------------
class TestResolveSecret:
    def test_env_var_wins(self, store_dir, monkeypatch):
        monkeypatch.setenv("MY_SECRET", "from-env")
        sec.set_secret("MY_SECRET", "from-store")
        assert sec.resolve_secret("MY_SECRET") == "from-env"

    def test_falls_back_to_store(self, store_dir):
        sec.set_secret("ONLY_STORE", "stored-val")
        assert sec.resolve_secret("ONLY_STORE") == "stored-val"

    def test_missing_returns_default(self, store_dir):
        assert sec.resolve_secret("NOT_ANYWHERE", default="dflt") == "dflt"

    def test_store_failure_returns_default(self, store_dir, monkeypatch):
        def boom(name, default=""):
            raise RuntimeError("store broken")

        monkeypatch.setattr(sec, "get_secret", boom)
        assert sec.resolve_secret("ANY", default="safe") == "safe"
