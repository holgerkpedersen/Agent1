"""Characterization tests for agent_core.llm.cache_io."""

from __future__ import annotations

import json
from pathlib import Path

from agent_core.llm.cache_io import (
    load_retry_params,
    save_retry_params,
    _cache_path,
    CACHE_FILENAME,
)


class TestCachePath:
    def test_no_workspace_returns_relative_path(self):
        path = _cache_path()
        assert path == Path(CACHE_FILENAME)

    def test_with_workspace_returns_absolute_path(self, tmp_path):
        path = _cache_path(str(tmp_path))
        assert path == tmp_path / CACHE_FILENAME


class TestLoadRetryParams:
    def test_missing_file_returns_defaults(self, tmp_path):
        params = load_retry_params(str(tmp_path))
        assert params["base_delay"] == 1.0
        assert params["max_retries"] == 3
        assert params["timeout_multiplier"] == 2.0
        assert params["token_limit_multiplier"] == 1.5

    def test_valid_file_returns_parsed_params(self, tmp_path):
        cache_file = tmp_path / CACHE_FILENAME
        data = {
            "base_delay": 2.5,
            "max_retries": 5,
            "timeout_multiplier": 3.0,
            "token_limit_multiplier": 2.0,
        }
        cache_file.write_text(json.dumps(data))

        params = load_retry_params(str(tmp_path))
        assert params["base_delay"] == 2.5
        assert params["max_retries"] == 5
        assert params["timeout_multiplier"] == 3.0
        assert params["token_limit_multiplier"] == 2.0

    def test_partial_file_uses_defaults_for_missing_keys(self, tmp_path):
        cache_file = tmp_path / CACHE_FILENAME
        cache_file.write_text(json.dumps({"base_delay": 5.0}))

        params = load_retry_params(str(tmp_path))
        assert params["base_delay"] == 5.0
        assert params["max_retries"] == 3  # default
        assert params["timeout_multiplier"] == 2.0  # default

    def test_corrupt_json_returns_defaults(self, tmp_path):
        cache_file = tmp_path / CACHE_FILENAME
        cache_file.write_text("not valid json {{{")

        params = load_retry_params(str(tmp_path))
        # Should return defaults on parse error
        assert params["base_delay"] == 1.0
        assert params["max_retries"] == 3

    def test_non_dict_json_returns_defaults(self, tmp_path):
        cache_file = tmp_path / CACHE_FILENAME
        cache_file.write_text(json.dumps([1, 2, 3]))

        params = load_retry_params(str(tmp_path))
        # Should return defaults when data is not a dict
        assert params["base_delay"] == 1.0


class TestSaveRetryParams:
    def test_creates_new_cache_file(self, tmp_path):
        params = {
            "base_delay": 3.0,
            "max_retries": 7,
            "timeout_multiplier": 2.5,
            "token_limit_multiplier": 1.8,
        }
        save_retry_params(params, str(tmp_path))

        cache_file = tmp_path / CACHE_FILENAME
        assert cache_file.exists()
        data = json.loads(cache_file.read_text())
        assert data["base_delay"] == 3.0
        assert data["max_retries"] == 7

    def test_overwrites_existing_file(self, tmp_path):
        params1 = {
            "base_delay": 1.0,
            "max_retries": 3,
            "timeout_multiplier": 2.0,
            "token_limit_multiplier": 1.5,
        }
        params2 = {
            "base_delay": 5.0,
            "max_retries": 10,
            "timeout_multiplier": 4.0,
            "token_limit_multiplier": 3.0,
        }

        save_retry_params(params1, str(tmp_path))
        save_retry_params(params2, str(tmp_path))

        loaded = load_retry_params(str(tmp_path))
        assert loaded["base_delay"] == 5.0
        assert loaded["max_retries"] == 10

    def test_roundtrip_preserves_values(self, tmp_path):
        original = {
            "base_delay": 2.75,
            "max_retries": 6,
            "timeout_multiplier": 3.5,
            "token_limit_multiplier": 2.25,
        }

        save_retry_params(original, str(tmp_path))
        loaded = load_retry_params(str(tmp_path))

        assert loaded == original
