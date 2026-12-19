"""Coverage for the ``paste`` workspace flag and doctor's git-hook probe.

Two gaps remained in the REPL plumbing commands:

* ``agent_core.commands.paste_cmd`` — the ``--workspace <path>`` branch that
  repoints the NLP loop at another checkout, and the ``--workspace`` form that
  has no value after it.  Both were untested, so a regression there would only
  surface when a user pasted text at a different workspace.
* ``agent_core.commands.doctor_cmd._hooks_configured`` — never executed at all
  (0% of the function).  Doctor must report the hook state without WRITING git
  config, and must survive a missing/failing ``git`` instead of crashing a
  read-only readiness check.

The doctor tests replace ``subprocess.run`` with a stand-in, so no real git is
invoked and the returncode/output branches are exercised for real.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import types

import pytest

from agent_core.commands.doctor_cmd import DoctorCommand, _hooks_configured
from agent_core.commands.paste_cmd import PasteCommand


class _PasteAgent:
    """Records what the paste command hands to the NLP loop."""

    def __init__(self) -> None:
        self.received: list[str] = []
        self._nlp_workspace = None

    async def chat_nlp(self, text, images=None) -> None:
        self.received.append(text)


def _run_paste(args: list[str], text: str = "hello\n") -> tuple[bool, _PasteAgent]:
    """Run ``paste`` with *text* on stdin, always restoring ``sys.stdin``."""
    import io

    agent = _PasteAgent()
    original = sys.stdin
    sys.stdin = io.StringIO(text)
    try:
        done = asyncio.run(PasteCommand().execute(args, agent))
    finally:
        sys.stdin = original
    return done, agent


# ── paste: --workspace ───────────────────────────────────────────────────


def test_paste_workspace_flag_repoints_the_nlp_loop(tmp_path) -> None:
    target = str(tmp_path)
    done, agent = _run_paste(["--workspace", target])

    assert done is True
    assert agent.received, "the pasted text must still reach the LLM path"
    assert agent._nlp_workspace == os.path.abspath(target), (
        "the workspace is stored as an absolute path"
    )


def test_paste_workspace_flag_without_a_value_is_ignored() -> None:
    """A trailing ``--workspace`` must not set a workspace or crash."""
    done, agent = _run_paste(["--workspace"])

    assert done is True
    assert agent._nlp_workspace is None
    assert agent.received, "the text is still analysed"


def test_paste_without_the_flag_leaves_the_workspace_alone() -> None:
    done, agent = _run_paste([])

    assert done is True
    assert agent._nlp_workspace is None


def test_paste_command_name_is_lowercase_paste() -> None:
    assert PasteCommand().name == "paste"


# ── doctor: _hooks_configured ────────────────────────────────────────────


def _fake_git(monkeypatch: pytest.MonkeyPatch, run) -> None:
    monkeypatch.setattr("subprocess.run", run)


def test_hooks_configured_true_when_git_points_at_githooks(
    monkeypatch, tmp_path
) -> None:
    _fake_git(
        monkeypatch,
        lambda *a, **k: subprocess.CompletedProcess([], 0, ".githooks\n", ""),
    )

    assert _hooks_configured(tmp_path) is True


def test_hooks_configured_false_when_the_key_is_unset(
    monkeypatch, tmp_path
) -> None:
    """`git config --get` exits 1 with no output when the key is missing."""
    _fake_git(
        monkeypatch, lambda *a, **k: subprocess.CompletedProcess([], 1, "", "")
    )

    assert _hooks_configured(tmp_path) is False


def test_hooks_configured_false_for_a_different_hooks_path(
    monkeypatch, tmp_path
) -> None:
    _fake_git(
        monkeypatch,
        lambda *a, **k: subprocess.CompletedProcess([], 0, "some/hooks\n", ""),
    )

    assert _hooks_configured(tmp_path) is False


def test_hooks_configured_survives_a_missing_git_binary(
    monkeypatch, tmp_path
) -> None:
    """No git on PATH must degrade to 'not configured', never raise."""

    def boom(*args, **kwargs):
        raise FileNotFoundError("git")

    _fake_git(monkeypatch, boom)

    assert _hooks_configured(tmp_path) is False


def test_hooks_configured_survives_a_timeout(monkeypatch, tmp_path) -> None:
    def slow(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 15)

    _fake_git(monkeypatch, slow)

    assert _hooks_configured(tmp_path) is False


# ── doctor: the report reflects the hook state ───────────────────────────


def test_doctor_reports_hooks_configured_without_writing(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    _fake_git(
        monkeypatch,
        lambda *a, **k: subprocess.CompletedProcess([], 0, ".githooks\n", ""),
    )
    before = sorted(p.name for p in tmp_path.iterdir())

    done = asyncio.run(
        DoctorCommand().execute(["--no-probe"], types.SimpleNamespace())
    )

    out = capsys.readouterr().out
    assert done is True
    assert "[OK  ] hooks: core.hooksPath set" in out, out
    assert sorted(p.name for p in tmp_path.iterdir()) == before, (
        "doctor is read-only: reporting hooks must not create files"
    )


def test_doctor_reports_hooks_unconfigured_when_not_configured(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    _fake_git(
        monkeypatch, lambda *a, **k: subprocess.CompletedProcess([], 1, "", "")
    )

    asyncio.run(DoctorCommand().execute(["--no-probe"], types.SimpleNamespace()))

    out = capsys.readouterr().out
    assert "[FAIL] hooks: not configured — run --setup" in out, out


def test_doctor_skips_the_git_call_without_a_dot_git_dir(
    monkeypatch, tmp_path, capsys
) -> None:
    """A checkout without ``.git`` must not shell out to git at all."""
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []

    def record(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess([], 0, ".githooks\n", "")

    _fake_git(monkeypatch, record)

    asyncio.run(DoctorCommand().execute(["--no-probe"], types.SimpleNamespace()))

    assert not calls, "no git process is started when there is no .git dir"
    assert "[FAIL] hooks: not configured — run --setup" in capsys.readouterr().out
