"""Characterization tests for path_utils.py.

Tests secure path validation and workspace sandboxing utilities.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from agent_core.entities import FileOperationError, SecurityViolationError
from agent_core.path_utils import (
    WorkspaceSandbox,
    normalize_path,
    resolve_path,
    safe_path,
    to_windows_path,
    workspace_path,
)


class TestToWindowsPath:
    """Test to_windows_path function."""

    def test_unix_style_c_drive(self):
        """Converts /c/... to C:\\... on Windows."""
        if os.name == "nt":
            result = to_windows_path("/c/Users/test")
            assert result.startswith("C:\\")
            assert "\\" in result
        else:
            # On POSIX, should be identity function
            result = to_windows_path("/c/Users/test")
            assert result == "/c/Users/test"

    def test_unix_style_d_drive(self):
        """Converts /d/... to D:\\... on Windows."""
        if os.name == "nt":
            result = to_windows_path("/d/projects/data")
            assert result.startswith("D:\\")
        else:
            result = to_windows_path("/d/projects/data")
            assert result == "/d/projects/data"

    def test_unix_style_root(self):
        """Converts /... to C:\\... on Windows."""
        if os.name == "nt":
            result = to_windows_path("/tmp/file.txt")
            assert result.startswith("C:\\")
        else:
            result = to_windows_path("/tmp/file.txt")
            assert result == "/tmp/file.txt"

    def test_already_windows_path(self):
        """Windows paths are returned unchanged."""
        if os.name == "nt":
            result = to_windows_path("C:\\Users\\test")
            assert result == "C:\\Users\\test"
        else:
            # On POSIX, identity function
            result = to_windows_path("C:\\Users\\test")
            assert result == "C:\\Users\\test"

    def test_relative_path(self):
        """Relative paths are returned unchanged."""
        result = to_windows_path("relative/path")
        assert result == "relative/path"


class TestResolvePath:
    """Test resolve_path function."""

    def test_resolve_absolute_path(self):
        """Resolves absolute path to string."""
        # Use a known absolute path
        if os.name == "nt":
            test_path = "C:\\Windows\\System32"
        else:
            test_path = "/tmp"

        result = resolve_path(test_path)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_resolve_relative_path(self):
        """Resolves relative path (may raise ValueError if cannot resolve)."""
        # Relative paths may fail depending on CWD
        try:
            result = resolve_path(".")
            assert isinstance(result, str)
        except ValueError:
            # Expected if path cannot be resolved
            pass

    def test_resolve_path_with_unix_style_on_windows(self):
        """Handles Unix-style paths on Windows."""
        if os.name == "nt":
            result = resolve_path("/c/temp")
            assert isinstance(result, str)


class TestSafePath:
    """Test safe_path function."""

    def test_strips_leading_dot_slash(self):
        """Strips leading ./ from path."""
        # This should work on any platform
        result = safe_path("./test/file.txt")
        assert isinstance(result, str)
        assert not result.startswith("./")

    def test_strips_leading_dot_backslash(self):
        """Strips leading .\\ from path (Windows)."""
        if os.name == "nt":
            result = safe_path(".\\test\\file.txt")
            assert isinstance(result, str)

    def test_absolute_path_unchanged(self):
        """Absolute paths are resolved without stripping."""
        if os.name == "nt":
            test_path = "C:\\absolute\\path"
        else:
            test_path = "/absolute/path"

        result = safe_path(test_path)
        assert isinstance(result, str)


class TestWorkspacePath:
    """Test workspace_path function."""

    def test_converts_backslashes_to_forward_slashes(self):
        """Converts backslashes to forward slashes."""
        result = workspace_path("C:\\Users\\test\\project")
        # On Windows, should have forward slashes
        if os.name == "nt":
            assert "\\" not in result or "/" in result
        else:
            # On POSIX, just replaces backslashes
            assert "\\" not in result

    def test_unix_style_c_drive_on_windows(self):
        """Converts /c/... to C:/... on Windows."""
        if os.name == "nt":
            result = workspace_path("/c/Users/test")
            assert result.startswith("C:/")
        else:
            # On POSIX, identity function (no rewriting)
            result = workspace_path("/c/Users/test")
            assert result == "/c/Users/test"

    def test_unix_style_root_on_windows(self):
        """Converts /... to C:/... on Windows."""
        if os.name == "nt":
            result = workspace_path("/tmp/file")
            assert result.startswith("C:/")
        else:
            # On POSIX, just replaces backslashes
            result = workspace_path("/tmp/file")
            assert "/" in result

    def test_already_forward_slash(self):
        """Paths with forward slashes are handled correctly."""
        result = workspace_path("/home/user/project")
        assert isinstance(result, str)


class TestNormalizePath:
    """Test normalize_path function."""

    def test_valid_path_within_workspace(self):
        """Returns resolved path for valid path within workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            test_file = workspace / "test.txt"
            test_file.touch()

            result = normalize_path("test.txt", workspace)
            assert isinstance(result, Path)
            assert result.exists()

    def test_absolute_path_within_workspace(self):
        """Handles absolute paths within workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir).resolve()
            test_file = workspace / "data.json"
            test_file.touch()

            result = normalize_path(str(test_file), workspace)
            assert isinstance(result, Path)
            assert result == test_file.resolve()

    def test_empty_path_raises_error(self):
        """Raises FileOperationError for empty path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            with pytest.raises(FileOperationError):
                normalize_path("", workspace)

    def test_whitespace_only_path_raises_error(self):
        """Raises FileOperationError for whitespace-only path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            with pytest.raises(FileOperationError):
                normalize_path("   ", workspace)

    def test_non_string_path_raises_error(self):
        """Raises FileOperationError for non-string input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            with pytest.raises(FileOperationError):
                normalize_path(123, workspace)  # type: ignore

    def test_path_escaping_workspace_raises_security_error(self):
        """Raises SecurityViolationError when path escapes workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            # Try to escape with ../
            with pytest.raises(SecurityViolationError, match="escapes workspace"):
                normalize_path("../../../etc/passwd", workspace)

    def test_symlink_policy_enforcement(self):
        """Rejects symlinks when follow_symlinks=False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            # Create a symlink (may not work on all platforms)
            target_file = workspace / "target.txt"
            target_file.touch()

            try:
                link_path = workspace / "link.txt"
                link_path.symlink_to(target_file)

                # With follow_symlinks=False, should raise error
                with pytest.raises(
                    SecurityViolationError, match="Symlinks are prohibited"
                ):
                    normalize_path("link.txt", workspace, follow_symlinks=False)

            except (OSError, AttributeError):
                # Symlinks may not be supported on this platform
                pytest.skip("Symlinks not supported on this platform")


class TestWorkspaceSandbox:
    """Test WorkspaceSandbox context manager."""

    def test_sandbox_initialization(self):
        """Initializes with workspace root and symlink policy."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = WorkspaceSandbox(tmpdir, follow_symlinks=False)
            assert sandbox.workspace_root == Path(tmpdir).resolve()
            assert sandbox.follow_symlinks is False

    def test_sandbox_resolve_path(self):
        """Resolves paths within sandbox boundary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            test_file = workspace / "data.txt"
            test_file.touch()

            with WorkspaceSandbox(workspace) as sandbox:
                result = sandbox.resolve_path("data.txt")
                assert isinstance(result, Path)
                assert result.exists()

    def test_sandbox_context_manager(self):
        """Works as context manager."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            with WorkspaceSandbox(workspace) as sandbox:
                assert sandbox.workspace_root == workspace.resolve()

    def test_sandbox_rejects_escaping_path(self):
        """Rejects paths that escape sandbox boundary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)

            with WorkspaceSandbox(workspace) as sandbox:
                with pytest.raises(SecurityViolationError):
                    sandbox.resolve_path("../../../outside")

    def test_sandbox_with_string_path(self):
        """Accepts string workspace root."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with WorkspaceSandbox(tmpdir) as sandbox:
                assert isinstance(sandbox.workspace_root, Path)


class TestPathUtilsIntegration:
    """Integration tests for path_utils module."""

    def test_full_path_resolution_workflow(self):
        """Can resolve and normalize paths in typical workflow."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir).resolve()
            subfolder = workspace / "src" / "components"
            subfolder.mkdir(parents=True)

            test_file = subfolder / "button.tsx"
            test_file.touch()

            # Use WorkspaceSandbox to resolve
            with WorkspaceSandbox(workspace) as sandbox:
                resolved = sandbox.resolve_path("src/components/button.tsx")
                assert resolved.exists()
                assert resolved.name == "button.tsx"

    def test_workspace_path_consistency(self):
        """workspace_path produces consistent format."""
        # Test that workspace_path always returns forward-slash format
        result = workspace_path("C:\\Users\\test\\project")
        if os.name == "nt":
            assert "/" in result or "\\" not in result

    def test_normalize_path_with_nested_structure(self):
        """normalize_path handles nested directory structures."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            deep_path = workspace / "a" / "b" / "c" / "d"
            deep_path.mkdir(parents=True)

            test_file = deep_path / "file.txt"
            test_file.touch()

            result = normalize_path("a/b/c/d/file.txt", workspace)
            assert result.exists()
            assert result.name == "file.txt"
