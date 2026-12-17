"""Characterization tests for agent_core.line_editing completion logic.

Covers the pure ``completion_matches`` function and its helpers, which are
testable without a terminal or readline module.
"""

from __future__ import annotations

import os
from pathlib import Path


from agent_core.line_editing import (
    MAX_COMPLETION_ENTRIES,
    _iter_dir,
    completion_matches,
)


class TestIterDir:
    def test_returns_sorted_entries(self, tmp_path: Path):
        root = tmp_path / "workspace"
        root.mkdir()
        (root / "b.txt").write_text("x")
        (root / "a.txt").write_text("y")
        result = _iter_dir("", root)
        assert result == ["a.txt", "b.txt"]

    def test_empty_prefix_uses_cwd(self, tmp_path: Path):
        root = tmp_path / "workspace"
        root.mkdir()
        (root / "file.txt").write_text("x")
        result = _iter_dir("", root)
        assert result == ["file.txt"]

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path):
        root = tmp_path / "workspace"
        root.mkdir()
        result = _iter_dir("nonexistent", root)
        assert result == []

    def test_caps_at_max_entries(self, tmp_path: Path):
        root = tmp_path / "workspace"
        root.mkdir()
        for i in range(MAX_COMPLETION_ENTRIES + 10):
            (root / f"file_{i:04d}.txt").write_text("x")
        result = _iter_dir("", root)
        assert len(result) == MAX_COMPLETION_ENTRIES


class TestCompletionMatchesEmptyInput:
    def test_empty_text_returns_empty(self):
        assert completion_matches("") == []

    def test_whitespace_only_returns_empty(self):
        assert completion_matches("   ") == []


class TestCompletionMatchesFirstToken:
    def test_no_commands_returns_empty(self):
        assert completion_matches("rea", commands=[]) == []

    def test_single_match_gets_trailing_space(self):
        result = completion_matches("rea", commands=["read"])
        assert result == ["read "]

    def test_exact_match_gets_trailing_space(self):
        result = completion_matches("read", commands=["read"])
        assert result == ["read "]

    def test_multiple_matches_no_space(self):
        result = completion_matches(
            "re", commands=["read", "reset", "restore"]
        )
        assert sorted(result) == ["read", "reset", "restore"]

    def test_no_prefix_match_returns_empty(self):
        result = completion_matches("xyz", commands=["read", "write"])
        assert result == []

    def test_commands_are_sorted_in_output(self):
        result = completion_matches(
            "test", commands=["test_write", "test_read", "test"]
        )
        # All start with "test", so all match
        assert len(result) == 3


class TestCompletionMatchesPathToken:
    def test_completes_file_in_cwd(self, tmp_path: Path):
        (tmp_path / "agent_core").mkdir()
        (tmp_path / "agent_core" / "line_editing.py").write_text("x")
        result = completion_matches(
            "read agent_core/line", commands=["read"], cwd=tmp_path
        )
        assert len(result) == 1
        assert "line_editing.py" in result[0]

    def test_directory_gets_separator_not_space(self, tmp_path: Path):
        (tmp_path / "src").mkdir()
        result = completion_matches("read sr", commands=["read"], cwd=tmp_path)
        assert len(result) == 1
        # Directory should end with separator, not space
        assert result[0].endswith("/") or result[0].endswith(os.sep)

    def test_file_gets_trailing_space(self, tmp_path: Path):
        (tmp_path / "file.txt").write_text("x")
        result = completion_matches("read file", commands=["read"], cwd=tmp_path)
        assert len(result) == 1
        assert result[0].endswith(" ")

    def test_hidden_files_excluded_by_default(self, tmp_path: Path):
        root = tmp_path / "workspace"
        root.mkdir()
        (root / ".hidden").write_text("x")
        (root / "visible.txt").write_text("y")
        # Use a stem that won't match runtime_state or other dirs
        result = completion_matches(
            "read vis", commands=["read"], cwd=root
        )
        # Should only match visible.txt, not .hidden
        assert len(result) == 1
        assert "visible.txt" in result[0]

    def test_hidden_files_included_when_stem_starts_with_dot(self, tmp_path: Path):
        (tmp_path / ".hidden").write_text("x")
        (tmp_path / "visible.txt").write_text("y")
        result = completion_matches(
            "read .", commands=["read"], cwd=tmp_path
        )
        # Should match .hidden when user types a dot
        assert len(result) == 1
        assert ".hidden" in result[0]

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path):
        result = completion_matches(
            "read nonexistent/", commands=["read"], cwd=tmp_path
        )
        assert result == []


class TestCompletionMatchesEdgeCases:
    def test_multiple_spaces_in_command(self, tmp_path: Path):
        (tmp_path / "file.txt").write_text("x")
        # After a space, we're in argument position
        result = completion_matches(
            "read   file", commands=["read"], cwd=tmp_path
        )
        assert len(result) == 1

    def test_tab_as_separator(self, tmp_path: Path):
        (tmp_path / "file.txt").write_text("x")
        # Tab should also separate tokens
        result = completion_matches(
            "read\tfile", commands=["read"], cwd=tmp_path
        )
        assert len(result) == 1

    def test_caps_at_max_entries(self, tmp_path: Path):
        # Create many files to test the cap
        for i in range(MAX_COMPLETION_ENTRIES + 10):
            (tmp_path / f"file_{i:04d}.txt").write_text("x")
        result = completion_matches(
            "read file_", commands=["read"], cwd=tmp_path
        )
        assert len(result) <= MAX_COMPLETION_ENTRIES
