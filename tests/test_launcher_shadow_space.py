"""Regression tests for the native launcher in ``C:\\Dev\\Agent1EXe``.

Bug: ``path_exists``, ``build_agent_path`` and ``print_err`` reserved only 8
bytes of stack frame (``sub rsp, 8``) before calling WinAPI.  That means the
callee had **no 32-byte shadow space** and homed its 5th argument
(``lpOverlapped = 0``) straight onto the caller's saved return address, so
``ret`` jumped to 0x0:

    Access violation - code c0000005
    Attempt to execute non-executable address 0000000000000000

The launcher is not in this repository (it lives in ``C:\\Dev\\Agent1EXe``), so
these tests skip when the checkout is absent, e.g. on CI.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

LAUNCHER_DIR = Path(os.environ.get("AGENT1_LAUNCHER_DIR", r"C:\Dev\Agent1EXe"))
ASM = LAUNCHER_DIR / "agent1.asm"
EXE = LAUNCHER_DIR / "agent1.exe"

# c0000005 as returned by subprocess on Windows.
ACCESS_VIOLATION = 0xC0000005

needs_asm = pytest.mark.skipif(
    not ASM.is_file(), reason=f"launcher source not present at {ASM}"
)
needs_exe = pytest.mark.skipif(
    not (os.name == "nt" and EXE.is_file()),
    reason=f"launcher binary not present at {EXE}",
)

_PROC_RE = re.compile(r"^(\w+)\s+PROC\b", re.IGNORECASE)
_ENDP_RE = re.compile(r"^(\w+)\s+ENDP\b", re.IGNORECASE)
_SUB_RSP_RE = re.compile(r"\bsub\s+rsp\s*,\s*([0-9A-Fa-f]+h?|\d+)\b", re.IGNORECASE)
_CALL_RE = re.compile(r"\bcall\s+\w+", re.IGNORECASE)


def _parse_int(token: str) -> int:
    """MASM integer literal: trailing 'h' means hex, otherwise decimal."""
    if token.lower().endswith("h"):
        return int(token[:-1], 16)
    return int(token, 10)


def _proc_bodies(source: str) -> dict[str, str]:
    """Map each ``NAME PROC`` .. ``NAME ENDP`` body to its text."""
    bodies: dict[str, list[str]] = {}
    current: str | None = None
    for raw in source.splitlines():
        line = raw.strip()
        opened = _PROC_RE.match(line)
        if opened:
            current = opened.group(1)
            bodies[current] = []
            continue
        closed = _ENDP_RE.match(line)
        if closed and current is not None:
            current = None
            continue
        if current is not None:
            bodies[current].append(raw)
    return {name: "\n".join(lines) for name, lines in bodies.items()}


@needs_asm
def test_every_calling_proc_reserves_shadow_space() -> None:
    """A proc that calls out must reserve >= 32 bytes of shadow space.

    Without it the callee spills its register args onto our return address.
    """
    offenders = []
    for name, body in _proc_bodies(ASM.read_text(encoding="utf-8")).items():
        if not _CALL_RE.search(body):
            continue  # leaf proc: nothing to home
        reserved = [m.group(1) for m in _SUB_RSP_RE.finditer(body)]
        biggest = max((_parse_int(tok) for tok in reserved), default=0)
        if biggest < 0x20:
            offenders.append(f"{name} (largest sub rsp = {biggest:#x})")

    assert not offenders, (
        "these procs call out without 32 bytes of shadow space, so the callee "
        "will overwrite the return address: " + ", ".join(offenders)
    )


@needs_asm
def test_known_regressed_procs_reserve_a_full_frame() -> None:
    """Pin the three procs that actually crashed the launcher."""
    bodies = _proc_bodies(ASM.read_text(encoding="utf-8"))
    for name in ("path_exists", "build_agent_path", "print_err"):
        assert name in bodies, f"{name} vanished from {ASM}"
        reserved = [_parse_int(m.group(1)) for m in _SUB_RSP_RE.finditer(bodies[name])]
        assert max(reserved, default=0) >= 0x20, (
            f"{name} regressed to an under-reserved frame: {reserved}"
        )
        assert "mov qword ptr [rsp+20h]" not in bodies[name] or max(reserved) >= 0x28, (
            f"{name} passes a 5th stack argument but reserved only {max(reserved):#x}"
        )


@needs_exe
def test_error_path_exits_cleanly_instead_of_faulting() -> None:
    """``print_err`` used to jump to 0x0; it must now exit 127.

    Forcing CreateProcessW to fail is the only way to reach ``print_err``
    (``AGENT1_PYTHON`` names an interpreter that does not exist).
    """
    env = dict(os.environ)
    env["AGENT1_PYTHON"] = "no-such-python-agent1-regression.exe"

    completed = subprocess.run(
        [str(EXE), "--help"],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )

    assert completed.returncode != ACCESS_VIOLATION & 0xFFFFFFFF, (
        "launcher faulted (access violation) on its own error path"
    )
    assert completed.returncode == 127, (
        f"expected EXIT_NOT_FOUND (127), got {completed.returncode}; "
        f"stderr={completed.stderr!r}"
    )
    assert "CreateProcess failed" in completed.stderr


@needs_exe
def test_help_matches_python_agent_py() -> None:
    """Parity: the launcher forwards to agent.py and keeps its exit code."""
    repo_agent = Path(r"C:\Dev\Agent1\agent.py")
    if not repo_agent.is_file():
        pytest.skip(f"agent.py not present at {repo_agent}")

    session = "launcher-regression-help"
    via_exe = subprocess.run(
        [str(EXE), "--session", session, "--help"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    via_py = subprocess.run(
        ["python", str(repo_agent), "--session", session, "--help"],
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert via_exe.returncode == via_py.returncode == 0
    assert "--session" in via_exe.stdout
    assert "--session" in via_py.stdout
