"""Characterization tests for shell_utils.py pure helper functions.

These tests document current behavior without asserting it is correct —
they are regression guards for future refactors.
"""

from __future__ import annotations

import os
from unittest.mock import patch


from agent_core.shell_utils import (
    _ps_call_operator,
    _pwsh_argv,
    blocked_shell_command,
    current_git_branch,
    is_full_pytest_command,
    is_pytest_command,
    is_subset_pytest_command,
    parse_ps_exit_marker,
    platform_shell_command_hint,
    pytest_full_suite_timeout,
    read_env_value,
    truncate_output,
    unix_command_hint,
    windows_command_hint,
)


# ---------------------------------------------------------------------------
# _ps_call_operator
# ---------------------------------------------------------------------------
class TestPsCallOperator:
    def test_prefixes_absolute_path_with_ampersand(self):
        cmd = r'"C:\Program Files\Python312\python.exe" -c "print(1)"'
        result = _ps_call_operator(cmd)
        assert result.startswith("& ")

    def test_leaves_already_prefixed_command_alone(self):
        cmd = r'& "C:\Program Files\Python312\python.exe" -c "print(1)"'
        result = _ps_call_operator(cmd)
        assert result == cmd

    def test_leaves_relative_path_alone(self):
        cmd = "python -c print(1)"
        result = _ps_call_operator(cmd)
        assert result == cmd

    def test_handles_bare_absolute_path(self):
        cmd = r"C:\Python312\python.exe -c print(1)"
        result = _ps_call_operator(cmd)
        assert result.startswith("& ")


# ---------------------------------------------------------------------------
# _pwsh_argv
# ---------------------------------------------------------------------------
class TestPwshArgv:
    def test_pwsh_returns_pwsh(self):
        assert _pwsh_argv("pwsh") == "pwsh"

    def test_powershell_returns_full_path(self):
        result = _pwsh_argv("powershell")
        assert "powershell.exe" in result
        assert "System32" in result


# ---------------------------------------------------------------------------
# parse_ps_exit_marker
# ---------------------------------------------------------------------------
class TestParsePsExitMarker:
    def test_extracts_exit_code_from_marker_line(self):
        output = "some output\n__AGENT1_EXIT__:0\n"
        cleaned, code = parse_ps_exit_marker(output)
        assert code == 0
        assert "__AGENT1_EXIT__" not in cleaned

    def test_extracts_nonzero_exit_code(self):
        output = "__AGENT1_EXIT__:3\n"
        cleaned, code = parse_ps_exit_marker(output)
        assert code == 3

    def test_no_marker_returns_none(self):
        output = "just some output"
        cleaned, code = parse_ps_exit_marker(output)
        assert code is None
        assert cleaned == output

    def test_handles_glued_marker(self):
        output = "output without newline__AGENT1_EXIT__:1"
        cleaned, code = parse_ps_exit_marker(output)
        assert code == 1
        assert "__AGENT1_EXIT__" not in cleaned


# ---------------------------------------------------------------------------
# current_git_branch
# ---------------------------------------------------------------------------
class TestCurrentGitBranch:
    def test_returns_branch_name_in_repo(self):
        branch = current_git_branch()
        assert isinstance(branch, str)
        assert len(branch) > 0

    def test_returns_head_on_error(self):
        # Non-existent directory should return "HEAD"
        branch = current_git_branch(cwd="/nonexistent/path/xyz")
        assert branch == "HEAD"


# ---------------------------------------------------------------------------
# unix_command_hint / windows_command_hint
# ---------------------------------------------------------------------------
class TestCommandHints:
    def test_unix_hint_for_dir(self):
        result = unix_command_hint("dir")
        assert "ls" in result

    def test_unix_hint_for_type(self):
        result = unix_command_hint("type file.txt")
        assert "cat" in result

    def test_unix_hint_unknown_command(self):
        result = unix_command_hint("unknown")
        assert result == ""

    def test_windows_hint_for_ls(self):
        result = windows_command_hint("ls")
        assert "dir" in result

    def test_windows_hint_for_cat(self):
        result = windows_command_hint("cat file.txt")
        assert "type" in result

    def test_windows_hint_unknown_command(self):
        result = windows_command_hint("unknown")
        assert result == ""


# ---------------------------------------------------------------------------
# truncate_output
# ---------------------------------------------------------------------------
class TestTruncateOutput:
    def test_empty_returns_placeholder(self):
        assert truncate_output("") == "(no output)"
        assert truncate_output(None) == "(no output)"

    def test_short_output_passes_through(self):
        text = "line1\nline2\nline3"
        result = truncate_output(text, max_lines=10, max_bytes=1000)
        assert result == text

    def test_truncates_long_lines(self):
        lines = [f"line{i}" for i in range(300)]
        text = "\n".join(lines)
        result = truncate_output(text, max_lines=200, max_bytes=1_000_000)
        assert "[truncated]" in result
        assert "100 more lines" in result

    def test_truncates_long_chars(self):
        text = "x" * 60_000
        result = truncate_output(text, max_lines=1000, max_bytes=50_000)
        assert "[truncated]" in result


# ---------------------------------------------------------------------------
# read_env_value
# ---------------------------------------------------------------------------
class TestReadEnvValue:
    def test_reads_existing_var(self):
        with patch.dict(os.environ, {"TEST_VAR": "test_value"}):
            assert read_env_value("TEST_VAR") == "test_value"

    def test_returns_default_for_missing_var(self):
        assert read_env_value("NONEXISTENT_VAR_XYZ", default="fallback") == "fallback"


# ---------------------------------------------------------------------------
# pytest helpers (delegation tests)
# ---------------------------------------------------------------------------
class TestPytestHelpers:
    def test_is_pytest_command_detects_pytest(self):
        assert is_pytest_command(["python", "-m", "pytest"]) is True
        assert is_pytest_command("python -m pytest tests/") is True

    def test_is_full_pytest_command_detects_full_run(self):
        assert is_full_pytest_command(["python", "-m", "pytest"]) is True
        assert is_full_pytest_command("python -m pytest") is True

    def test_is_subset_pytest_command_detects_selector_flags(self):
        # Subset = selector flags (--lf/--nf/--testmon), NOT a targeted path.
        assert is_subset_pytest_command(["python", "-m", "pytest", "--lf"]) is True
        assert is_subset_pytest_command("python -m pytest --testmon") is True

    def test_targeted_path_is_not_subset(self):
        # A file path is a targeted run, not a subset-selector run.
        assert is_subset_pytest_command(["pytest", "tests/test_x.py"]) is False

    def test_pytest_full_suite_timeout_returns_float(self):
        timeout = pytest_full_suite_timeout()
        assert isinstance(timeout, float)
        assert timeout > 0


# ---------------------------------------------------------------------------
# blocked_shell_command (delegation to security.allowlist)
# ---------------------------------------------------------------------------
class TestBlockedShellCommand:
    def test_blocks_rm_rf(self):
        result = blocked_shell_command("rm -rf /")
        assert result is not None

    def test_allows_safe_command(self):
        result = blocked_shell_command("ls -la")
        assert result is None


# ---------------------------------------------------------------------------
# platform_shell_command_hint (platform-aware)
# ---------------------------------------------------------------------------
class TestPlatformShellCommandHint:
    def test_returns_string(self):
        hint = platform_shell_command_hint()
        assert isinstance(hint, str)
        assert len(hint) > 0

    @patch("agent_core.shell_utils.os.name", "nt")
    def test_windows_platform_uses_unix_hint(self):
        # On Windows, the hint is about what Unix tools are missing
        hint = platform_shell_command_hint()
        assert "no Unix tools" in hint or "tail/grep/ls" in hint

    @patch("agent_core.shell_utils.os.name", "posix")
    def test_posix_platform_uses_windows_hint(self):
        # On POSIX, the hint is about what Windows commands are missing
        hint = platform_shell_command_hint()
        assert "cmd.exe" in hint or "PowerShell" in hint
