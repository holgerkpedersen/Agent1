"""Characterization tests for agent_core.llm.workspace_prefs."""

from __future__ import annotations

import json

import pytest
from agent_core.llm.workspace_prefs import (
    get_pref,
    set_pref,
    WorkspacePrefsError,
    _pref_path,
)


class TestGetPref:
    def test_non_path_raises(self):
        msg = "workspace must be a pathlib.Path"
        with pytest.raises(WorkspacePrefsError, match=msg):
            get_pref("not-a-path", "key")  # type: ignore

    def test_missing_file_returns_none(self, tmp_path):
        assert get_pref(tmp_path, "missing_key") is None

    def test_existing_key_returns_value(self, tmp_path):
        pref_dir = tmp_path / ".workspace"
        pref_dir.mkdir()
        pref_file = pref_dir / "agent_llm_prefs.json"
        pref_file.write_text(json.dumps({"model": "gpt-4"}))

        assert get_pref(tmp_path, "model") == "gpt-4"

    def test_missing_key_returns_none(self, tmp_path):
        pref_dir = tmp_path / ".workspace"
        pref_dir.mkdir()
        pref_file = pref_dir / "agent_llm_prefs.json"
        pref_file.write_text(json.dumps({"other": "value"}))

        assert get_pref(tmp_path, "nonexistent") is None

    def test_corrupt_json_raises(self, tmp_path):
        pref_dir = tmp_path / ".workspace"
        pref_dir.mkdir()
        pref_file = pref_dir / "agent_llm_prefs.json"
        pref_file.write_text("not valid json {{{")

        with pytest.raises(WorkspacePrefsError, match="Failed to read prefs file"):
            get_pref(tmp_path, "key")


class TestSetPref:
    def test_non_path_raises(self):
        msg = "workspace must be a pathlib.Path"
        with pytest.raises(WorkspacePrefsError, match=msg):
            set_pref("not-a-path", "key", "value")  # type: ignore

    def test_creates_new_file(self, tmp_path):
        set_pref(tmp_path, "model", "claude-3")

        pref_file = _pref_path(tmp_path)
        assert pref_file.exists()
        data = json.loads(pref_file.read_text())
        assert data["model"] == "claude-3"

    def test_updates_existing_file(self, tmp_path):
        set_pref(tmp_path, "key1", "value1")
        set_pref(tmp_path, "key2", "value2")

        pref_file = _pref_path(tmp_path)
        data = json.loads(pref_file.read_text())
        assert data["key1"] == "value1"
        assert data["key2"] == "value2"

    def test_overwrites_existing_key(self, tmp_path):
        set_pref(tmp_path, "model", "old")
        set_pref(tmp_path, "model", "new")

        assert get_pref(tmp_path, "model") == "new"


class TestPrefPath:
    def test_returns_correct_path(self, tmp_path):
        path = _pref_path(tmp_path)
        assert path == tmp_path / ".workspace" / "agent_llm_prefs.json"
