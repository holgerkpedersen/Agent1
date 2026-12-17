"""Characterization tests for agent_core.security.allowlist.

Covers the shell command allow-list: normalization, destructive-pattern
detection, strict-mode run-shell policy, and dynamic registration.
"""

from __future__ import annotations

import pytest

from agent_core.security import allowlist as al


@pytest.fixture(autouse=True)
def _restore_dynamic_allowlist():
    """Snapshot and restore the module-level dynamic allow-list after each test."""
    snapshot = set(al._dynamic_allowlist)
    yield
    al._dynamic_allowlist.clear()
    al._dynamic_allowlist.update(snapshot)


class TestNormalize:
    def test_lowercases(self) -> None:
        assert al._normalize("PYTHON") == "python"

    def test_strips_exe(self) -> None:
        assert al._normalize("git.exe") == "git"

    def test_strips_bat_and_cmd(self) -> None:
        assert al._normalize("tool.bat") == "tool"
        assert al._normalize("tool.cmd") == "tool"

    def test_strips_whitespace(self) -> None:
        assert al._normalize("  git  ") == "git"


class TestBasename:
    def test_bare_name(self) -> None:
        assert al._basename("git") == "git"

    def test_unix_path(self) -> None:
        assert al._basename("/usr/bin/git") == "git"

    def test_windows_path(self) -> None:
        assert al._basename(r"C:\Program Files\Git\bin\git.exe") == "git.exe"

    def test_strips_quotes(self) -> None:
        assert al._basename('"git"') == "git"


class TestStripQuotedSegments:
    def test_double_quoted_blanked(self) -> None:
        result = al._strip_quoted_segments('python -c "import sys; sys.exit(3)"')
        assert ";" not in result
        assert "python -c" in result

    def test_single_quoted_blanked(self) -> None:
        result = al._strip_quoted_segments("echo 'hello world'")
        assert "hello" not in result

    def test_length_preserved(self) -> None:
        cmd = 'git commit -m "fix: a && b"'
        assert len(al._strip_quoted_segments(cmd)) == len(cmd)


class TestBlankedQuoteMask:
    def test_quoted_span_masked_with_at(self) -> None:
        result = al._blanked_quote_mask('echo "hello"')
        assert "@" in result

    def test_length_preserved(self) -> None:
        cmd = 'git commit -m "fix: a && b"'
        assert len(al._blanked_quote_mask(cmd)) == len(cmd)


class TestSegmentInvocations:
    def test_simple_command(self) -> None:
        result = al._segment_invocations("git status", "git status")
        assert result == ["git"]

    def test_chained_commands(self) -> None:
        masked = al._blanked_quote_mask("git status && ls")
        result = al._segment_invocations(masked, "git status && ls")
        assert "git" in result
        assert "ls" in result


class TestFindUnsafeShellPattern:
    def test_empty_returns_none(self) -> None:
        assert al.find_unsafe_shell_pattern("") is None

    def test_chaining_detected(self) -> None:
        result = al.find_unsafe_shell_pattern("git status && rm -rf /")
        assert result is not None
        assert "&&" in result

    def test_pipe_detected(self) -> None:
        assert al.find_unsafe_shell_pattern("ls | grep x") is not None

    def test_redirection_detected(self) -> None:
        assert al.find_unsafe_shell_pattern("echo hi > out.txt") is not None

    def test_safe_command_returns_none(self) -> None:
        assert al.find_unsafe_shell_pattern("git status") is None


class TestFindDestructiveShellPattern:
    def test_empty_returns_none(self) -> None:
        assert al.find_destructive_shell_pattern("") is None

    def test_rm_rf_detected(self) -> None:
        result = al.find_destructive_shell_pattern("rm -rf /")
        assert result is not None
        assert "recursive" in result.lower() or "rm" in result.lower()

    def test_shutdown_detected(self) -> None:
        assert al.find_destructive_shell_pattern("shutdown /s") is not None

    def test_format_drive_detected(self) -> None:
        assert al.find_destructive_shell_pattern("format c:") is not None

    def test_safe_command_returns_none(self) -> None:
        assert al.find_destructive_shell_pattern("git status") is None


class TestScanCommand:
    def test_destructive_checked_first(self) -> None:
        result = al.scan_command("rm -rf /tmp/x && ls")
        assert result is not None

    def test_safe_command_returns_none(self) -> None:
        assert al.scan_command("git status") is None

    def test_metacharacter_in_quoted_arg_not_flagged(self) -> None:
        # The semicolon inside quotes is blanked before the structural scan.
        result = al.scan_command('python -c "import sys; print(1)"')
        assert result is None


class TestIsCommandAllowed:
    def test_static_allowed(self) -> None:
        assert al.is_command_allowed("git") is True

    def test_case_insensitive(self) -> None:
        assert al.is_command_allowed("GIT") is True

    def test_exe_suffix_stripped(self) -> None:
        assert al.is_command_allowed("python.exe") is True

    def test_unknown_rejected(self) -> None:
        assert al.is_command_allowed("curl") is False


class TestRegisterUnregister:
    def test_register_adds_to_dynamic(self) -> None:
        al.register_command("mytool")
        assert al.is_command_allowed("mytool") is True

    def test_unregister_removes_dynamic(self) -> None:
        al.register_command("mytool2")
        assert al.unregister_command("mytool2") is True
        assert al.is_command_allowed("mytool2") is False

    def test_cannot_unregister_static(self) -> None:
        assert al.unregister_command("git") is False

    def test_unregister_unknown_returns_false(self) -> None:
        assert al.unregister_command("never_registered_xyz") is False


class TestGetAllowedCommands:
    def test_includes_static(self) -> None:
        allowed = al.get_allowed_commands()
        assert "git" in allowed
        assert "python" in allowed

    def test_includes_dynamic(self) -> None:
        al.register_command("extra_tool")
        assert "extra_tool" in al.get_allowed_commands()


class TestIsRunShellAllowed:
    def test_python_allowed(self) -> None:
        assert al.is_run_shell_allowed("python") is True

    def test_git_allowed(self) -> None:
        assert al.is_run_shell_allowed("git") is True

    def test_curl_not_allowed(self) -> None:
        assert al.is_run_shell_allowed("curl") is False


class TestModuleHelpers:
    def test_module_is_allowed_pytest(self) -> None:
        assert al._module_is_allowed("pytest") is True

    def test_module_is_allowed_pip_submodule(self) -> None:
        # pip.* covers pip and pip._internal
        assert al._module_is_allowed("pip") is True
        assert al._module_is_allowed("pip._internal") is True

    def test_unknown_module_not_allowed(self) -> None:
        assert al._module_is_allowed("requests") is False

    def test_subcommand_blocked_pip_install(self) -> None:
        assert al._module_subcommand_blocked("pip", "install") is True

    def test_subcommand_not_blocked_pip_show(self) -> None:
        assert al._module_subcommand_blocked("pip", "show") is False


class TestFindRunShellPattern:
    def test_empty_returns_none(self) -> None:
        assert al.find_run_shell_pattern("") is None

    def test_python_c_rejected(self) -> None:
        result = al.find_run_shell_pattern('python -c "print(1)"')
        assert result is not None

    def test_invoke_expression_rejected(self) -> None:
        result = al.find_run_shell_pattern("Invoke-Expression something")
        assert result is not None

    def test_pip_install_rejected(self) -> None:
        result = al.find_run_shell_pattern("python -m pip install requests")
        assert result is not None

    def test_pytest_allowed(self) -> None:
        assert al.find_run_shell_pattern("python -m pytest tests/") is None

    def test_git_status_allowed(self) -> None:
        assert al.find_run_shell_pattern("git status") is None

    def test_unlisted_binary_rejected(self) -> None:
        result = al.find_run_shell_pattern("curl http://example.com")
        assert result is not None


class TestLooksLikePathHelpers:
    """Sanity checks on the pure helpers used by decisions path detection."""

    def test_normalize_idempotent(self) -> None:
        once = al._normalize("Git.EXE")
        twice = al._normalize(once)
        assert once == twice
