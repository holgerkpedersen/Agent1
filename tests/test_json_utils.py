"""Characterization tests for agent_core.json_utils.

Covers _read_json_quarantining and _quarantine with real temp files.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_core.json_utils import _quarantine, _read_json_quarantining


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


# ---------------------------------------------------------------------------
# _read_json_quarantining — happy path
# ---------------------------------------------------------------------------
class TestReadJsonHappyPath:
    def test_reads_valid_json(self, tmp_dir):
        p = tmp_dir / "data.json"
        p.write_text('{"key": "value"}', encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == {"key": "value"}

    def test_reads_list_json(self, tmp_dir):
        p = tmp_dir / "list.json"
        p.write_text("[1, 2, 3]", encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == [1, 2, 3]

    def test_reads_nested_json(self, tmp_dir):
        data = {"a": {"b": [1, 2]}, "c": True}
        p = tmp_dir / "nested.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == data


# ---------------------------------------------------------------------------
# _read_json_quarantining — missing file
# ---------------------------------------------------------------------------
class TestReadJsonMissingFile:
    def test_returns_empty_dict_by_default(self, tmp_dir):
        p = tmp_dir / "nonexistent.json"
        result = _read_json_quarantining(p)
        assert result == {}

    def test_returns_custom_default(self, tmp_dir):
        p = tmp_dir / "nonexistent.json"
        result = _read_json_quarantining(p, default=[])
        assert result == []

    def test_none_default_becomes_empty_dict(self, tmp_dir):
        p = tmp_dir / "nonexistent.json"
        result = _read_json_quarantining(p, default=None)
        assert result == {}


# ---------------------------------------------------------------------------
# _read_json_quarantining — corrupted JSON
# ---------------------------------------------------------------------------
class TestReadJsonCorrupted:
    def test_quarantines_corrupted_file(self, tmp_dir):
        p = tmp_dir / "bad.json"
        p.write_text("{not valid json!!!", encoding="utf-8")
        result = _read_json_quarantining(p, label="test data")
        # Should return default since parsing failed
        assert result == {}
        # Original file should be gone (quarantined)
        assert not p.exists()
        # A .bad-* file should exist
        bad_files = list(tmp_dir.glob("*.bad-*"))
        assert len(bad_files) == 1

    def test_corrupted_returns_custom_default(self, tmp_dir):
        p = tmp_dir / "bad2.json"
        p.write_text("[broken", encoding="utf-8")
        result = _read_json_quarantining(p, default={"fallback": True})
        assert result == {"fallback": True}

    def test_corrupted_file_is_renamed_with_bad_prefix(self, tmp_dir):
        p = tmp_dir / "corrupt.json"
        p.write_text("{{{", encoding="utf-8")
        _read_json_quarantining(p)
        bad_files = list(tmp_dir.glob("*.bad-*"))
        assert len(bad_files) == 1
        assert bad_files[0].name.startswith("corrupt.json.bad-")


# ---------------------------------------------------------------------------
# _quarantine
# ---------------------------------------------------------------------------
class TestQuarantine:
    def test_moves_file_with_timestamp_suffix(self, tmp_dir):
        p = tmp_dir / "target.json"
        p.write_text("data", encoding="utf-8")
        _quarantine(p)
        assert not p.exists()
        bad_files = list(tmp_dir.glob("*.bad-*"))
        assert len(bad_files) == 1

    def test_nonexistent_file_is_noop(self, tmp_dir):
        p = tmp_dir / "ghost.json"
        # Should not raise
        _quarantine(p)
        assert not p.exists()

    def test_quarantine_preserves_content(self, tmp_dir):
        content = '{"important": true}'
        p = tmp_dir / "data.json"
        p.write_text(content, encoding="utf-8")
        _quarantine(p)
        bad_files = list(tmp_dir.glob("*.bad-*"))
        assert len(bad_files) == 1
        assert bad_files[0].read_text(encoding="utf-8") == content


# ---------------------------------------------------------------------------
# Edge cases with string paths
# ---------------------------------------------------------------------------
class TestStringPaths:
    def test_accepts_string_path(self, tmp_dir):
        p = str(tmp_dir / "strpath.json")
        Path(p).write_text('{"ok": 1}', encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == {"ok": 1}

    def test_accepts_pathlike(self, tmp_dir):
        p = tmp_dir / "pathlike.json"
        p.write_text('{"ok": 2}', encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == {"ok": 2}
