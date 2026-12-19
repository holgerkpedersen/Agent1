"""Edge-branch characterization for ``agent_core.shell_utils``.

Complements ``tests/test_shell_utils_helpers.py`` and
``tests/test_shell_communication.py`` by driving the branches those never
reach:

* ``_windows_shell_token`` on the no-psutil env fallback (both outcomes),
* ``detect_shell`` on POSIX when ``SHELL`` names a POSIX-family shell,
* ``run_shell_command``'s documented raw-alias escape hatch and its POSIX
  wrapping branch,
* ``shell_command_hint``'s platform dispatch (win32 vs. everything else),
* every branch of ``run_subprocess_captured``: the success path, the env
  merge, the timeout message and the launch-failure path.

The platform is faked (``shell_utils.os`` / ``shell_utils.sys``) so the suite
asserts the same branches on Windows and POSIX CI.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from agent_core import shell_utils
from agent_core import subprocess_utils as su


# ── _windows_shell_token: the no-psutil env fallback ──────────────────────


def test_windows_shell_token_without_psutil_uses_env_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No psutil -> PS session env vars decide (best-effort fallback)."""
    monkeypatch.setattr(su, "_psutil", None)
    for var in shell_utils._PS_SESSION_ENV:
        monkeypatch.delenv(var, raising=False)
    # No PS evidence at all: cmd.exe.
    assert shell_utils._windows_shell_token() == "cmd"
    # One PS session var present: powershell.
    monkeypatch.setenv("PSModulePath", "C:\\PowerShell\\Modules")
    assert shell_utils._windows_shell_token() == "powershell"


def test_windows_shell_token_with_psutil_walks_the_process_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With psutil the walk decides; env vars are then irrelevant."""
    monkeypatch.setattr(su, "_psutil", object())
    monkeypatch.setenv("PSModulePath", "C:\\PowerShell\\Modules")
    monkeypatch.setattr(su, "_walk_for_powershell", lambda: False)
    assert shell_utils._windows_shell_token() == "cmd"
    monkeypatch.setattr(su, "_walk_for_powershell", lambda: True)
    assert shell_utils._windows_shell_token() == "powershell"


# ── detect_shell: the POSIX SHELL branch ──────────────────────────────────


def test_detect_shell_posix_reads_a_recognised_shell_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On POSIX a POSIX-family ``SHELL`` names the executing shell."""
    fake_os = SimpleNamespace(name="posix", environ=os.environ, path=os.path)
    monkeypatch.setattr(shell_utils, "os", fake_os)
    monkeypatch.delenv("AGENT1_SHELL", raising=False)
    monkeypatch.setenv("SHELL", "/bin/zsh")
    assert shell_utils.detect_shell() == "zsh"

    monkeypatch.setenv("SHELL", "/usr/local/bin/fish")
    assert shell_utils.detect_shell() == "fish"


def test_detect_shell_posix_keeps_an_unknown_shell_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrecognised SHELL is passed through (not forced to bash)."""
    fake_os = SimpleNamespace(name="posix", environ=os.environ, path=os.path)
    monkeypatch.setattr(shell_utils, "os", fake_os)
    monkeypatch.delenv("AGENT1_SHELL", raising=False)
    monkeypatch.setenv("SHELL", "/bin/tcsh")
    # "tcsh" is not in _POSIX_SHELLS, so the token is the raw name.
    assert shell_utils.detect_shell() == "tcsh"


# ── run_shell_command: the raw alias and the POSIX wrapper ────────────────


@pytest.mark.parametrize("alias", ["none", "off", "raw", "default"])
def test_run_shell_command_raw_alias_returns_the_bare_command(
    monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    """The documented escape hatch: plain execution, no shell wrapper."""
    monkeypatch.setenv("AGENT1_SHELL", alias)
    assert shell_utils.run_shell_command("echo hi") == ["echo hi"]


def test_run_shell_command_posix_shell_wraps_with_dash_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A POSIX shell token becomes ``[shell, "-c", command]``."""
    monkeypatch.setenv("AGENT1_SHELL", "bash")
    assert shell_utils.run_shell_command("echo hi") == ["bash", "-c", "echo hi"]


def test_run_shell_command_cmd_routes_through_comspec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cmd branch honours COMSPEC and falls back to cmd.exe."""
    monkeypatch.setenv("AGENT1_SHELL", "cmd")
    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    assert shell_utils.run_shell_command("dir") == [
        r"C:\Windows\System32\cmd.exe",
        "/c",
        "dir",
    ]
    monkeypatch.delenv("COMSPEC")
    argv = shell_utils.run_shell_command("dir")
    assert argv[0].lower().endswith("cmd.exe")
    assert argv[1:] == ["/c", "dir"]


# ── shell_command_hint: the platform dispatch ─────────────────────────────


def test_shell_command_hint_dispatches_to_windows_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On win32 the Unix command gets its Windows equivalent."""
    monkeypatch.setattr(shell_utils, "sys", SimpleNamespace(platform="win32"))
    assert shell_utils.shell_command_hint("ls") == "(on Windows: dir)"
    assert shell_utils.shell_command_hint("grep") == "(on Windows: findstr)"


def test_shell_command_hint_dispatches_to_unix_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off win32 the Windows command gets its Unix equivalent."""
    monkeypatch.setattr(shell_utils, "sys", SimpleNamespace(platform="linux"))
    assert shell_utils.shell_command_hint("dir") == "(on Unix: ls)"
    assert shell_utils.shell_command_hint("findstr") == "(on Unix: grep)"


# ── run_subprocess_captured: success, env merge, timeout, failure ─────────


def test_run_subprocess_captured_returns_code_and_streams() -> None:
    script = "import sys; print('hi'); print('oops', file=sys.stderr)"
    code, out, err = shell_utils.run_subprocess_captured(
        [sys.executable, "-c", script]
    )
    assert code == 0
    assert out.strip() == "hi"
    assert err.strip() == "oops"


def test_run_subprocess_captured_merges_the_env_overlay() -> None:
    """The env overlay is merged ON TOP of os.environ, not replacing it."""
    code, out, _err = shell_utils.run_subprocess_captured(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ.get('AGENT1_TEST_VAR', ''))",
        ],
        env={"AGENT1_TEST_VAR": "xyz"},
    )
    assert code == 0
    assert out.strip() == "xyz"


def test_run_subprocess_captured_reports_a_timeout() -> None:
    code, out, err = shell_utils.run_subprocess_captured(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout=1,
    )
    assert code == -1
    assert out == ""
    assert err == "Timed out after 1s"


def test_run_subprocess_captured_reports_a_launch_failure() -> None:
    code, out, err = shell_utils.run_subprocess_captured(
        ["definitely-not-a-real-binary-agent1-xyz"]
    )
    assert code == -1
    assert out == ""
    assert err, "the launch failure must be reported in stderr"


def test_run_subprocess_captured_honours_cwd() -> None:
    code, out, _err = shell_utils.run_subprocess_captured(
        [sys.executable, "-c", "import os; print(os.getcwd())"],
        cwd=os.path.abspath(os.sep),
    )
    assert code == 0
    assert out.strip().rstrip("\\/") == os.path.abspath(os.sep).rstrip("\\/")
