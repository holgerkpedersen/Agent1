"""Tests for turn_loop stale file tracking functions.

Covers check_stale_files() and invalidate_stale() which track file modification
times to detect when files have changed since last read.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_core.turn_loop import check_stale_files, invalidate_stale


@pytest.fixture
def temp_workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace with test files."""
    (tmp_path / "file1.py").write_text("x = 1\n")
    (tmp_path / "file2.py").write_text("y = 2\n")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "file3.py").write_text("z = 3\n")
    return tmp_path


@pytest.fixture
def agent_with_mtimes(temp_workspace: Path) -> Mock:
    """Create a mock agent with file mtimes tracked."""
    agent = Mock()
    agent.workspace = str(temp_workspace)

    # Track mtimes for all test files
    file1 = temp_workspace / "file1.py"
    file2 = temp_workspace / "file2.py"
    file3 = temp_workspace / "subdir" / "file3.py"

    agent._file_mtimes = {
        str(file1): os.path.getmtime(file1),
        str(file2): os.path.getmtime(file2),
        str(file3): os.path.getmtime(file3),
    }
    agent._files_read = set(agent._file_mtimes.keys())
    agent._semantic_index = {"cached": "data"}

    return agent


class TestCheckStaleFiles:
    """Tests for check_stale_files()."""

    def test_no_changes_returns_empty(self, agent_with_mtimes):
        """When no files have changed, returns empty list."""
        stale = check_stale_files(agent_with_mtimes)
        assert stale == []

    def test_modified_file_detected(self, temp_workspace, agent_with_mtimes):
        """Detects when a file's mtime has changed."""
        file1 = temp_workspace / "file1.py"

        # Modify the file (this updates mtime)
        time.sleep(0.01)  # Ensure mtime changes
        file1.write_text("x = 999\n")

        stale = check_stale_files(agent_with_mtimes)
        assert str(file1) in stale
        assert len(stale) == 1

    def test_multiple_modified_files_detected(self, temp_workspace, agent_with_mtimes):
        """Detects multiple modified files."""
        file1 = temp_workspace / "file1.py"
        file2 = temp_workspace / "file2.py"

        time.sleep(0.01)
        file1.write_text("x = 999\n")
        file2.write_text("y = 888\n")

        stale = check_stale_files(agent_with_mtimes)
        assert len(stale) == 2
        assert str(file1) in stale
        assert str(file2) in stale

    def test_deleted_file_detected(self, temp_workspace, agent_with_mtimes):
        """Detects when a tracked file is deleted (FileNotFoundError)."""
        file3 = temp_workspace / "subdir" / "file3.py"

        # Delete the file
        file3.unlink()

        stale = check_stale_files(agent_with_mtimes)
        assert str(file3) in stale

    def test_unreadable_file_logs_warning(self, agent_with_mtimes, caplog):
        """OSError on stat logs a warning but doesn't crash."""
        # Add a file that can't be stat'd (simulate with mock)
        bad_path = "/nonexistent/path/file.py"
        agent_with_mtimes._file_mtimes[bad_path] = 12345.0

        with caplog.at_level("WARNING"):
            stale = check_stale_files(agent_with_mtimes)

        # Should not crash, but file should be in stale list
        assert bad_path in stale

    def test_empty_mtimes_returns_empty(self):
        """Agent with no tracked files returns empty list."""
        agent = Mock()
        agent._file_mtimes = {}

        stale = check_stale_files(agent)
        assert stale == []


class TestInvalidateStale:
    """Tests for invalidate_stale()."""

    def test_no_stale_files_returns_zero(self, agent_with_mtimes):
        """When no files are stale, returns 0 and doesn't modify state."""
        count = invalidate_stale(agent_with_mtimes)

        assert count == 0
        # State should be unchanged
        assert len(agent_with_mtimes._file_mtimes) == 3
        assert len(agent_with_mtimes._files_read) == 3

    def test_stale_file_removed_from_tracking(self, temp_workspace, agent_with_mtimes):
        """Stale file is removed from _file_mtimes and _files_read."""
        file1 = temp_workspace / "file1.py"

        # Modify the file
        time.sleep(0.01)
        file1.write_text("x = 999\n")

        count = invalidate_stale(agent_with_mtimes)

        assert count == 1
        assert str(file1) not in agent_with_mtimes._file_mtimes
        assert str(file1) not in agent_with_mtimes._files_read

    def test_multiple_stale_files_all_removed(self, temp_workspace, agent_with_mtimes):
        """All stale files are removed."""
        file1 = temp_workspace / "file1.py"
        file2 = temp_workspace / "file2.py"

        time.sleep(0.01)
        file1.write_text("x = 999\n")
        file2.write_text("y = 888\n")

        count = invalidate_stale(agent_with_mtimes)

        assert count == 2
        assert str(file1) not in agent_with_mtimes._file_mtimes
        assert str(file2) not in agent_with_mtimes._file_mtimes

    def test_semantic_index_cleared_when_stale_found(
        self, temp_workspace, agent_with_mtimes
    ):
        """Semantic index is cleared when stale files are found."""
        file1 = temp_workspace / "file1.py"

        time.sleep(0.01)
        file1.write_text("x = 999\n")

        # Verify index exists before
        assert len(agent_with_mtimes._semantic_index) > 0

        invalidate_stale(agent_with_mtimes)

        # Index should be cleared (empty dict)
        assert len(agent_with_mtimes._semantic_index) == 0

    def test_semantic_index_not_cleared_when_no_stale(self, agent_with_mtimes):
        """Semantic index is NOT cleared when no stale files found."""
        original_len = len(agent_with_mtimes._semantic_index)

        invalidate_stale(agent_with_mtimes)

        # Index should remain unchanged
        assert len(agent_with_mtimes._semantic_index) == original_len

    def test_deleted_file_invalidated(self, temp_workspace, agent_with_mtimes):
        """Deleted file is properly invalidated."""
        file3 = temp_workspace / "subdir" / "file3.py"

        # Delete the file
        file3.unlink()

        count = invalidate_stale(agent_with_mtimes)

        assert count == 1
        assert str(file3) not in agent_with_mtimes._file_mtimes
        assert str(file3) not in agent_with_mtimes._files_read

    def test_mixed_stale_and_fresh_files(self, temp_workspace, agent_with_mtimes):
        """Only stale files are removed, fresh files remain."""
        file1 = temp_workspace / "file1.py"
        file2 = temp_workspace / "file2.py"

        # Modify only file1
        time.sleep(0.01)
        file1.write_text("x = 999\n")

        count = invalidate_stale(agent_with_mtimes)

        assert count == 1
        # file1 should be gone
        assert str(file1) not in agent_with_mtimes._file_mtimes
        # file2 and file3 should remain
        assert str(file2) in agent_with_mtimes._file_mtimes
        assert len(agent_with_mtimes._file_mtimes) == 2


class TestIntegrationScenario:
    """Integration tests simulating real usage patterns."""

    def test_read_modify_read_cycle(self, temp_workspace):
        """Simulates: read file -> modify it -> detect staleness."""
        agent = Mock()
        agent.workspace = str(temp_workspace)
        agent._semantic_index = {}

        file1 = temp_workspace / "file1.py"

        # Initial state: file tracked
        agent._file_mtimes = {str(file1): os.path.getmtime(file1)}
        agent._files_read = {str(file1)}

        # No stale files initially
        assert check_stale_files(agent) == []

        # Modify the file
        time.sleep(0.01)
        file1.write_text("x = 999\n")

        # Now it should be detected as stale
        stale = check_stale_files(agent)
        assert str(file1) in stale

        # Invalidate removes it
        count = invalidate_stale(agent)
        assert count == 1
        assert str(file1) not in agent._file_mtimes

    def test_multiple_reads_and_modifications(self, temp_workspace):
        """Simulates multiple read/modify cycles."""
        agent = Mock()
        agent.workspace = str(temp_workspace)
        agent._semantic_index = {}

        file1 = temp_workspace / "file1.py"
        file2 = temp_workspace / "file2.py"

        # Track both files
        agent._file_mtimes = {
            str(file1): os.path.getmtime(file1),
            str(file2): os.path.getmtime(file2),
        }
        agent._files_read = set(agent._file_mtimes.keys())

        # Modify file1
        time.sleep(0.01)
        file1.write_text("x = 999\n")

        # Detect and invalidate file1
        stale = check_stale_files(agent)
        assert len(stale) == 1
        invalidate_stale(agent)

        # Now only file2 should be tracked
        assert str(file1) not in agent._file_mtimes
        assert str(file2) in agent._file_mtimes

        # Modify file2
        time.sleep(0.01)
        file2.write_text("y = 888\n")

        # Detect and invalidate file2
        stale = check_stale_files(agent)
        assert len(stale) == 1
        invalidate_stale(agent)

        # Now no files should be tracked
        assert len(agent._file_mtimes) == 0
