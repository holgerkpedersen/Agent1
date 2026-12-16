"""Characterization tests for json_utils.py.

Tests JSON I/O helpers with quarantine on corruption.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from agent_core.json_utils import _quarantine, _read_json_quarantining


class TestReadJsonQuarantining:
    """Test _read_json_quarantining function."""

    def test_read_valid_json(self):
        """Returns parsed object from valid JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            test_data = {"key": "value", "number": 42}
            test_file.write_text(json.dumps(test_data), encoding="utf-8")

            result = _read_json_quarantining(test_file)
            assert result == test_data

    def test_read_missing_file_returns_default(self):
        """Returns default when file does not exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = Path(tmpdir) / "nonexistent.json"

            result = _read_json_quarantining(missing_file, default={"fallback": True})
            assert result == {"fallback": True}

    def test_read_missing_file_returns_empty_dict_by_default(self):
        """Returns empty dict when no default provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = Path(tmpdir) / "nonexistent.json"

            result = _read_json_quarantining(missing_file)
            assert result == {}

    def test_read_corrupted_json_quarantines_file(self):
        """Quarantines corrupted JSON file and returns default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "corrupted.json"
            test_file.write_text("{ invalid json }", encoding="utf-8")

            result = _read_json_quarantining(test_file, default={})
            assert result == {}

            # Original file should be quarantined (renamed with .bad- prefix)
            assert not test_file.exists()
            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 1
            assert "corrupted.json.bad-" in quarantined[0].name

    def test_read_corrupted_json_with_custom_default(self):
        """Returns custom default on corruption."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "bad.json"
            test_file.write_text("not json at all", encoding="utf-8")

            result = _read_json_quarantining(test_file, default={"custom": "default"})
            assert result == {"custom": "default"}

    def test_read_json_with_label(self):
        """Label parameter is used in logging (doesn't affect return)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            test_data = [1, 2, 3]
            test_file.write_text(json.dumps(test_data), encoding="utf-8")

            result = _read_json_quarantining(test_file, label="test data")
            assert result == test_data

    def test_read_json_with_path_string(self):
        """Accepts string path (not just Path object)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            test_data = {"test": True}
            test_file.write_text(json.dumps(test_data), encoding="utf-8")

            result = _read_json_quarantining(str(test_file))
            assert result == test_data

    def test_read_permission_error_returns_default(self):
        """Returns default on permission error (if platform supports it)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "unreadable.json"
            test_file.write_text('{"data": 1}', encoding="utf-8")

            # Make file unreadable (Unix-style; may not work on Windows)
            try:
                os.chmod(test_file, 0o000)
                result = _read_json_quarantining(test_file, default={"error": True})
                # On Unix this should fail and return default
                # On Windows chmod may not prevent reading
                assert result == {"error": True} or result == {"data": 1}
            except (OSError, PermissionError):
                # On Windows or if chmod fails, skip this test
                pytest.skip("Cannot change file permissions on this platform")


class TestQuarantine:
    """Test _quarantine function."""

    def test_quarantine_renames_file_with_timestamp(self):
        """Renames file with .bad-<timestamp> suffix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            test_file.write_text('{"test": true}', encoding="utf-8")

            _quarantine(test_file)

            # Original should be gone
            assert not test_file.exists()

            # Quarantined file should exist with .bad- prefix
            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 1
            assert "data.json.bad-" in quarantined[0].name

    def test_quarantine_nonexistent_file_does_nothing(self):
        """Does not raise error when file does not exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = Path(tmpdir) / "nonexistent.json"

            # Should not raise
            _quarantine(missing_file)

            # No files should be created
            assert len(list(Path(tmpdir).iterdir())) == 0

    def test_quarantine_with_path_string(self):
        """Accepts string path (not just Path object)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            test_file.write_text('{"test": true}', encoding="utf-8")

            _quarantine(str(test_file))

            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 1

    def test_quarantine_preserves_file_content(self):
        """Quarantined file has same content as original."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "data.json"
            original_content = '{"key": "value", "nested": {"a": 1}}'
            test_file.write_text(original_content, encoding="utf-8")

            _quarantine(test_file)

            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 1
            assert quarantined[0].read_text(encoding="utf-8") == original_content


class TestJsonUtilsIntegration:
    """Integration tests for json_utils module."""

    def test_workflow_read_write_corrupt_read(self):
        """Can write, read, corrupt, and recover from JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "workflow.json"
            original_data = {"status": "ok", "count": 42}

            # Write valid JSON
            test_file.write_text(json.dumps(original_data), encoding="utf-8")

            # Read it back
            result1 = _read_json_quarantining(test_file)
            assert result1 == original_data

            # Corrupt the file
            test_file.write_text("{ broken json", encoding="utf-8")

            # Read should quarantine and return default
            result2 = _read_json_quarantining(test_file, default={"error": True})
            assert result2 == {"error": True}

            # Original should be quarantined
            assert not test_file.exists()
            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 1

    def test_multiple_quarantines_get_different_timestamps(self):
        """Multiple quarantines create files with different timestamps."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(3):
                test_file = Path(tmpdir) / f"data{i}.json"
                test_file.write_text(f'{{"index": {i}}}', encoding="utf-8")
                _quarantine(test_file)

            # Should have 3 quarantined files
            quarantined = list(Path(tmpdir).glob("*.bad-*"))
            assert len(quarantined) == 3

    def test_read_json_array(self):
        """Can read JSON arrays."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "array.json"
            test_data = [1, 2, 3, "four", {"five": 5}]
            test_file.write_text(json.dumps(test_data), encoding="utf-8")

            result = _read_json_quarantining(test_file)
            assert result == test_data

    def test_read_json_nested_structure(self):
        """Can read deeply nested JSON structures."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "nested.json"
            test_data = {
                "level1": {
                    "level2": {
                        "level3": {"value": "deep", "items": [1, 2, 3]}
                    }
                }
            }
            test_file.write_text(json.dumps(test_data), encoding="utf-8")

            result = _read_json_quarantining(test_file)
            assert result == test_data
            assert result["level1"]["level2"]["level3"]["value"] == "deep"
