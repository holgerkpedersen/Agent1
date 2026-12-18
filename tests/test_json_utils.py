"""Characterization tests for agent_core.json_utils.

Covers _read_json_quarantining and _quarantine: valid reads, missing
files, corrupted JSON quarantine, and generic read failures.
"""

from __future__ import annotations

import json


from agent_core.json_utils import _quarantine, _read_json_quarantining


class TestReadJsonQuarantining:
    def test_reads_valid_json(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text(json.dumps({"key": "value"}), encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == {"key": "value"}

    def test_missing_file_returns_empty_dict_by_default(self, tmp_path):
        p = tmp_path / "missing.json"
        result = _read_json_quarantining(p)
        # default is None -> returns {}
        assert result == {}

    def test_missing_file_returns_given_default(self, tmp_path):
        p = tmp_path / "missing.json"
        result = _read_json_quarantining(p, default={"fallback": True})
        assert result == {"fallback": True}

    def test_corrupted_json_quarantines_and_returns_default(self, tmp_path):
        p = tmp_path / "corrupt.json"
        p.write_text("{not valid json!!", encoding="utf-8")
        result = _read_json_quarantining(p, label="test-data")
        # Returns default (None -> {})
        assert result == {}
        # Original file should be quarantined (moved aside)
        assert not p.exists()
        # A .bad-* file should exist in the same directory
        bad_files = list(tmp_path.glob("*.bad-*"))
        assert len(bad_files) == 1

    def test_corrupted_json_with_explicit_default(self, tmp_path):
        p = tmp_path / "corrupt.json"
        p.write_text("{{{", encoding="utf-8")
        result = _read_json_quarantining(p, default=[1, 2, 3])
        assert result == [1, 2, 3]

    def test_reads_list_json(self, tmp_path):
        p = tmp_path / "list.json"
        p.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        result = _read_json_quarantining(p)
        assert result == [1, 2, 3]


class TestQuarantine:
    def test_quarantine_moves_file(self, tmp_path):
        p = tmp_path / "file.json"
        p.write_text("data", encoding="utf-8")
        _quarantine(p)
        assert not p.exists()
        bad_files = list(tmp_path.glob("*.bad-*"))
        assert len(bad_files) == 1

    def test_quarantine_nonexistent_file_is_noop(self, tmp_path):
        p = tmp_path / "nonexistent.json"
        # Should not raise
        _quarantine(p)
        assert not p.exists()

    def test_quarantine_naming_convention(self, tmp_path):
        p = tmp_path / "test.json"
        p.write_text("content", encoding="utf-8")
        _quarantine(p)
        bad_files = list(tmp_path.glob("*.bad-*"))
        assert len(bad_files) == 1
        # The quarantined file should contain the original content
        assert bad_files[0].read_text(encoding="utf-8") == "content"
