"""Parity tests: ``agent1.exe`` must behave like ``python agent.py``.

The native launcher (``C:\\Dev\\Agent1EXe\\agent1.asm``) only resolves an
interpreter and a script, then spawns ``python.exe agent.py <argv...>`` with an
inherited environment and working directory.  That design is easy to break
silently in two ways that stay invisible until an agent works in the wrong
checkout or against the wrong config:

* the launcher resolves its own ``agent.py`` and could therefore start the
  child in a directory that is *not* the checkout the operator is standing in,
  so the child would adopt the launcher folder as its workspace and miss
  ``C:\\Dev\\Agent1\\.env`` (different model chain, different tools);
* ``SearchPathW`` finds ``python.exe`` on ``PATH``, which may be a different
  interpreter than the ``.venv`` the operator activated.

Both are checked from the launcher's OWN directory (the double-click case,
where ``cwd != repo``), which is exactly where the old behaviour diverged.

Two probe rules learned the hard way:

* importing ``agent_core`` from a foreign cwd is NOT a valid probe --
  ``agent.py`` performs the workspace bootstrap itself, so only a real process
  run shows the effective workspace;
* ``--list-sessions`` exits *before* the ``Workspace:`` banner is printed, so a
  workspace probe must feed the interactive entry point a ``quit`` command.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER_DIR = Path(os.environ.get("AGENT1_LAUNCHER_DIR", r"C:\Dev\Agent1EXe"))
EXE = LAUNCHER_DIR / "agent1.exe"
REPO = Path(os.environ.get("AGENT1_REPO", r"C:\Dev\Agent1"))
AGENT_PY = REPO / "agent.py"

needs_exe = pytest.mark.skipif(
    not (os.name == "nt" and EXE.is_file()),
    reason=f"launcher binary not present at {EXE}",
)
needs_repo = pytest.mark.skipif(
    not AGENT_PY.is_file(), reason=f"agent.py not present at {AGENT_PY}"
)

_WORKSPACE_RE = re.compile(r"^Workspace:\s*(.+?)\s*$", re.MULTILINE)


@pytest.fixture()
def session_args(tmp_path: Path) -> list[str]:
    """Session flags that keep the probe out of the operator's real sessions.

    ``--new-session`` (not ``--session``) is required: resuming a session that
    does not exist exits before the banner is printed.
    """
    return _session_args(tmp_path, "launcher-parity")


def _session_args(tmp_path: Path, name: str) -> list[str]:
    """Fresh session flags under *tmp_path* -- one root per probe run.

    Two runs must never share a root: ``--new-session`` refuses a name that
    already exists, and the parity test runs both entry points.
    """
    return ["--new-session", name, "--session-root", str(tmp_path / name)]


def _run_from_launcher_dir(
    argv: list[str], *, stdin_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run *argv* with the launcher directory as cwd (the double-click case).

    The ``Workspace:`` banner is printed by the interactive entry point only,
    so a workspace probe must feed the REPL a command that quits immediately.
    """
    return subprocess.run(
        argv,
        cwd=str(LAUNCHER_DIR),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


def _expected_workspace() -> Path:
    """The root this checkout resolves to: its configured root, else the checkout.

    The launcher's real obligation is to reach the *same* answer ``agent.py``
    reaches from a foreign cwd -- which is this checkout's configured
    ``AGENT_WORKSPACE_ROOT`` when one is set, and the checkout itself only when
    none is.  Asserting ``== REPO`` unconditionally encoded the un-configured
    case as if it were the contract, so it failed on any machine that actually
    sets the documented variable (the case the setting exists for).
    """
    from agent_core.workspace import configured_workspace

    return Path(configured_workspace() or str(REPO))


def _printed_workspace(completed: subprocess.CompletedProcess[str]) -> str:
    match = _WORKSPACE_RE.search(completed.stdout)
    if not match:
        pytest.fail(
            "no 'Workspace:' banner line; the entry point changed its output.\n"
            f"stdout={completed.stdout[:2000]!r}\nstderr={completed.stderr[:2000]!r}"
        )
    return match.group(1).strip()


@needs_exe
@needs_repo
def test_exe_adopts_the_repo_workspace_when_started_elsewhere(
    session_args: list[str],
) -> None:
    """Started from its own folder, the launcher must still use the checkout.

    The child inherits cwd = ``Agent1EXe``.  If ``agent.py`` failed to adopt
    its own checkout, the banner would name the launcher folder and every
    relative path and tool call would resolve outside the repo.
    """
    completed = _run_from_launcher_dir(
        [str(EXE), *session_args], stdin_text="quit\n"
    )
    assert completed.returncode == 0, (
        f"launcher exited {completed.returncode}; stderr={completed.stderr[:2000]!r}"
    )
    workspace = _printed_workspace(completed)
    expected = _expected_workspace()
    assert os.path.normcase(os.path.abspath(workspace)) == os.path.normcase(
        os.path.abspath(str(expected))
    ), f"launcher adopted {workspace!r}, expected {str(expected)!r}"


@needs_exe
@needs_repo
def test_exe_and_python_agent_agree_on_the_workspace(tmp_path: Path) -> None:
    """The launcher must report the same workspace as ``python agent.py``."""
    exe_args = _session_args(tmp_path, "via-exe")
    py_args = _session_args(tmp_path, "via-py")
    via_exe = _run_from_launcher_dir([str(EXE), *exe_args], stdin_text="quit\n")
    via_py = _run_from_launcher_dir(
        [sys.executable, str(AGENT_PY), *py_args], stdin_text="quit\n"
    )

    assert via_exe.returncode == 0, f"launcher: {via_exe.stderr[:2000]!r}"
    assert via_py.returncode == 0, f"agent.py: {via_py.stderr[:2000]!r}"

    exe_workspace = _printed_workspace(via_exe)
    py_workspace = _printed_workspace(via_py)
    assert os.path.normcase(exe_workspace) == os.path.normcase(py_workspace), (
        "the launcher and `python agent.py` disagree about the workspace: "
        f"{exe_workspace!r} vs {py_workspace!r}"
    )


@needs_exe
@needs_repo
def test_launcher_forwards_args_to_the_same_interpreter(
    session_args: list[str],
) -> None:
    """Parity of argv forwarding: the launcher keeps the child's exit code.

    ``--help`` exits before the banner, so this compares exit codes and the
    help text only.
    """
    via_exe = _run_from_launcher_dir([str(EXE), *session_args, "--help"])
    via_py = _run_from_launcher_dir(
        [sys.executable, str(AGENT_PY), *session_args, "--help"]
    )

    assert via_exe.returncode == via_py.returncode == 0
    assert "--session" in via_exe.stdout
    assert "--session" in via_py.stdout
