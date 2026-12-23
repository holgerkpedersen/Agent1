"""Characterization tests for agent_core.shell_utils hint functions.

These are the three remaining untested public functions in shell_utils:
- platform_unix_hint
- platform_windows_hint
- git_commit_quoting_hint

They return static guidance strings appended to run-tool output when a
shell mismatch is detected (Unix tools on Windows, cmd/PowerShell builtins
on POSIX, or PowerShell-mangled git commit messages).
"""

from __future__ import annotations

import pytest

from agent_core.shell_utils import (
    detect_shell,
    git_commit_quoting_hint,
    platform_unix_hint,
    platform_windows_hint,
)


class TestPlatformUnixHint:
    """Test the Unix-tools-missing-on-Windows hint."""

    def test_returns_non_empty_string(self):
        result = platform_unix_hint()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_mentions_shell_name(self):
        """The hint must name the current shell so the model knows context."""
        result = platform_unix_hint()
        shell = detect_shell()
        # The hint includes the shell name in parentheses
        assert shell in result or "shell" in result.lower()

    def test_mentions_unix_tools(self):
        """The hint must list the Unix tools that are missing."""
        result = platform_unix_hint()
        assert "tail" in result
        assert "grep" in result
        assert "ls" in result

    def test_mentions_python_module_invocation(self):
        """The hint must tell the model to use 'python -m <tool>'."""
        result = platform_unix_hint()
        assert "python -m" in result

    def test_mentions_python_one_liner(self):
        """The hint must suggest python -c as an alternative."""
        result = platform_unix_hint()
        assert 'python -c' in result

    def test_starts_with_newline(self):
        """Hints are appended to output, so they start with a newline."""
        result = platform_unix_hint()
        assert result.startswith("\n")


class TestPlatformWindowsHint:
    """Test the Windows-builtins-missing-on-POSIX hint."""

    def test_returns_non_empty_string(self):
        result = platform_windows_hint()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_mentions_cmd_builtins(self):
        """The hint must list cmd.exe builtins that are missing."""
        result = platform_windows_hint()
        assert "dir" in result
        assert "type" in result
        assert "findstr" in result

    def test_mentions_powershell_cmdlets(self):
        """The hint must list PowerShell cmdlets that are missing."""
        result = platform_windows_hint()
        assert "Get-ChildItem" in result
        assert "Select-String" in result

    def test_mentions_unix_alternatives(self):
        """The hint must suggest Unix alternatives."""
        result = platform_windows_hint()
        assert "ls" in result
        assert "cat" in result
        assert "grep" in result

    def test_starts_with_newline(self):
        """Hints are appended to output, so they start with a newline."""
        result = platform_windows_hint()
        assert result.startswith("\n")


class TestGitCommitQuotingHint:
    """Test the git commit quoting failure hint."""

    def test_returns_non_empty_string(self):
        result = git_commit_quoting_hint()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_mentions_git_commit(self):
        """The hint must reference git commit."""
        result = git_commit_quoting_hint()
        assert "git commit" in result

    def test_mentions_file_based_commit(self):
        """The hint must suggest writing to a file and using -F."""
        result = git_commit_quoting_hint()
        assert "-F" in result or "file" in result.lower()

    def test_mentions_powershell_metacharacters(self):
        """The hint must warn about PowerShell metacharacters."""
        result = git_commit_quoting_hint()
        assert "@" in result or "metacharacter" in result.lower()

    def test_starts_with_newline(self):
        """Hints are appended to output, so they start with a newline."""
        result = git_commit_quoting_hint()
        assert result.startswith("\n")


class TestHintConsistency:
    """Test that hints are consistent and well-formed."""

    def test_all_hints_start_with_newline(self):
        """All hint functions must return strings starting with newline."""
        hints = [platform_unix_hint, platform_windows_hint, git_commit_quoting_hint]
        for hint_fn in hints:
            result = hint_fn()
            assert result.startswith("\n"), (
                f"{hint_fn.__name__} should start with newline"
            )

    def test_all_hints_are_strings(self):
        """All hint functions must return strings."""
        hints = [platform_unix_hint, platform_windows_hint, git_commit_quoting_hint]
        for hint_fn in hints:
            result = hint_fn()
            assert isinstance(result, str), (
                f"{hint_fn.__name__} should return str"
            )

    def test_hints_are_not_empty(self):
        """All hints must have content."""
        hints = [platform_unix_hint, platform_windows_hint, git_commit_quoting_hint]
        for hint_fn in hints:
            result = hint_fn()
            assert len(result.strip()) > 0, (
                f"{hint_fn.__name__} should not be empty"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
