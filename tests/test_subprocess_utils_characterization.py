"""Characterization tests for agent_core.subprocess_utils.

Covers the async subprocess runner, shell-safety guard, shell metadata,
and helper functions used by the run tool.
"""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from agent_core.exceptions import ToolExecutionError
from agent_core.subprocess_utils import (
    _args_are_shell_safe,
    _join_for_cmd,
    _posix_guidance,
    run_subprocess_with_timeout,
    shell_info,
)


# ---------------------------------------------------------------------------
# _args_are_shell_safe
# ---------------------------------------------------------------------------
class TestArgsAreShellSafe:
    def test_no_args_is_safe(self):
        assert _args_are_shell_safe(["echo"]) is True

    def test_simple_args_are_safe(self):
        assert _args_are_shell_safe(["echo", "hello", "world"]) is True

    def test_pipe_rejected(self):
        assert _args_are_shell_safe(["echo", "foo|bar"]) is False

    def test_ampersand_rejected(self):
        assert _args_are_shell_safe(["echo", "foo&bar"]) is False

    def test_semicolon_rejected(self):
        assert _args_are_shell_safe(["echo", "foo;bar"]) is False

    def test_dollar_sign_rejected(self):
        assert _args_are_shell_safe(["echo", "$HOME"]) is False

    def test_parentheses_rejected(self):
        assert _args_are_shell_safe(["echo", "(test)"]) is False

    def test_redirect_rejected(self):
        assert _args_are_shell_safe(["echo", "foo>bar"]) is False

    def test_backtick_rejected(self):
        assert _args_are_shell_safe(["echo", "`command`"]) is False

    def test_newline_rejected(self):
        assert _args_are_shell_safe(["echo", "foo\nbar"]) is False


# ---------------------------------------------------------------------------
# _join_for_cmd
# ---------------------------------------------------------------------------
class TestJoinForCmd:
    def test_joins_simple_command(self):
        result = _join_for_cmd(["echo", "hello", "world"])
        assert result == "echo hello world"

    def test_preserves_spaces_in_args(self):
        result = _join_for_cmd(["echo", "hello world", "foo"])
        assert result == "echo hello world foo"


# ---------------------------------------------------------------------------
# _posix_guidance
# ---------------------------------------------------------------------------
class TestPosixGuidance:
    def test_returns_string_with_shell_name(self):
        result = _posix_guidance("bash")
        assert isinstance(result, str)
        assert "bash" in result

    def test_mentions_no_cmd_builtins(self):
        result = _posix_guidance("sh")
        assert "cmd.exe" in result or "NO cmd.exe" in result

    def test_mentions_forward_slash(self):
        result = _posix_guidance("zsh")
        assert "forward-slash" in result


# ---------------------------------------------------------------------------
# shell_info (delegates to shell_utils.detect_shell)
# ---------------------------------------------------------------------------
class TestShellInfo:
    @patch("agent_core.shell_utils.detect_shell", return_value="cmd")
    def test_cmd_returns_cmd_exe_metadata(self, mock_detect):
        info = shell_info()
        assert info["name"] == "cmd.exe"
        assert info["flag"] == "/c"
        assert info["separator"] == "&"
        assert "cmd.exe syntax" in info["guidance"]

    @patch("agent_core.shell_utils.detect_shell", return_value="powershell")
    def test_powershell_returns_powershell_metadata(self, mock_detect):
        info = shell_info()
        assert info["name"] == "powershell.exe"
        assert info["flag"] == "-Command"
        assert info["separator"] == ";"
        assert "PowerShell syntax" in info["guidance"]

    @patch("agent_core.shell_utils.detect_shell", return_value="pwsh")
    def test_pwsh_returns_pwsh_metadata(self, mock_detect):
        info = shell_info()
        assert info["name"] == "pwsh"
        assert info["flag"] == "-Command"
        assert info["separator"] == ";"

    @patch("agent_core.shell_utils.detect_shell", return_value="bash")
    def test_bash_returns_posix_metadata(self, mock_detect):
        info = shell_info()
        assert info["name"] == "bash"
        assert info["flag"] == "-c"
        assert info["separator"] == "&&"
        assert "forward-slash" in info["guidance"]

    @patch("agent_core.shell_utils.detect_shell", return_value="zsh")
    def test_zsh_returns_posix_metadata(self, mock_detect):
        info = shell_info()
        assert info["name"] == "zsh"
        assert info["flag"] == "-c"


# ---------------------------------------------------------------------------
# run_subprocess_with_timeout (async integration)
# ---------------------------------------------------------------------------
class TestRunSubprocessWithTimeout:
    @pytest.mark.asyncio
    async def test_runs_simple_command(self):
        # Use a command that exists on all platforms
        if sys.platform == "win32":
            cmd = ["cmd", "/c", "echo", "test"]
        else:
            cmd = ["/bin/echo", "test"]

        code, stdout, stderr = await run_subprocess_with_timeout(cmd, timeout_sec=5.0)
        assert code == 0
        assert b"test" in stdout

    @pytest.mark.asyncio
    async def test_captures_stderr(self):
        if sys.platform == "win32":
            cmd = ["cmd", "/c", "echo", "error", "1>&2"]
        else:
            cmd = ["/bin/sh", "-c", "echo error >&2"]

        code, stdout, stderr = await run_subprocess_with_timeout(cmd, timeout_sec=5.0)
        assert code == 0
        assert b"error" in stderr

    @pytest.mark.asyncio
    async def test_nonzero_exit_code(self):
        if sys.platform == "win32":
            cmd = ["cmd", "/c", "exit", "42"]
        else:
            cmd = ["/bin/sh", "-c", "exit 42"]

        code, stdout, stderr = await run_subprocess_with_timeout(cmd, timeout_sec=5.0)
        assert code == 42

    @pytest.mark.asyncio
    async def test_timeout_raises_tool_execution_error(self):
        # Use python -c "import time; time.sleep(10)" — works on all platforms
        cmd = [sys.executable, "-c", "import time; time.sleep(10)"]

        with pytest.raises(ToolExecutionError, match="Timed out"):
            await run_subprocess_with_timeout(cmd, timeout_sec=0.5)

    @pytest.mark.asyncio
    async def test_file_not_found_raises_tool_execution_error(self):
        cmd = ["nonexistent_command_xyz_12345"]
        with pytest.raises(ToolExecutionError, match="Executable not found"):
            await run_subprocess_with_timeout(cmd, timeout_sec=5.0)

    @pytest.mark.asyncio
    async def test_shell_builtin_fallback_on_windows(self):
        # On Windows, "echo" is a builtin; the fallback should work
        if sys.platform == "win32":
            cmd = ["echo", "hello"]
            code, stdout, stderr = await run_subprocess_with_timeout(
                cmd, timeout_sec=5.0
            )
            assert code == 0
            assert b"hello" in stdout

    @pytest.mark.asyncio
    async def test_shell_builtin_with_dangerous_args_rejected(self):
        # A builtin with metacharacters must NOT fall back to a shell.
        # The "no standalone executable" condition is FORCED instead of being
        # inferred from the host: Git for Windows ships usr/bin/echo.exe, so a
        # plain `echo` lookup resolves and the guarded fallback is never
        # entered - the command simply ran and the test raised nothing.
        async def _file_not_found(*args, **kwargs):
            raise FileNotFoundError(args[0] if args else "echo")

        cmd = ["echo", "foo|bar"]
        with patch("asyncio.create_subprocess_exec", side_effect=_file_not_found):
            with pytest.raises(ToolExecutionError, match="Executable not found"):
                await run_subprocess_with_timeout(cmd, timeout_sec=5.0)

    @pytest.mark.asyncio
    async def test_respects_cwd(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write a file in the temp dir
            test_file = os.path.join(tmpdir, "test.txt")
            with open(test_file, "w") as f:
                f.write("content")

            if sys.platform == "win32":
                cmd = ["cmd", "/c", "type", "test.txt"]
            else:
                cmd = ["/bin/cat", "test.txt"]

            code, stdout, stderr = await run_subprocess_with_timeout(
                cmd, timeout_sec=5.0, cwd=tmpdir
            )
            assert code == 0
            assert b"content" in stdout
