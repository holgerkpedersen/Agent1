"""Regression tests for the ``workflow --from <spec>`` input resolution.

The bug: ``workflow . --from plan.txt`` crashed with a bare
``FileNotFoundError: C:\\Dev\\Agent1\\plan.txt`` even though the file existed
in the shell's CWD.  A relative spec was joined onto the AGENT workspace (not
the invocation CWD) and nothing checked that it existed, so the crash surfaced
deep inside ``execute()`` after a run folder and LLM probe had already run.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_core.commands.workflow_cmd import WorkflowCommand


class _StopPipeline(Exception):
    """Sentinel: abort the pipeline right after the spec was loaded."""


class _StubLLM:
    """First call answers the LM Studio probe, the next stops the pipeline."""

    def __init__(self, calls_before_stop: int = 1) -> None:
        self.calls = 0
        self._calls_before_stop = calls_before_stop

    async def chat(self, *args, **kwargs) -> str:
        self.calls += 1
        if self.calls <= self._calls_before_stop:
            return "ready"
        raise _StopPipeline


class _StubAgent:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = str(workspace)
        self.llm = _StubLLM()


def _run(args: list[str], agent: _StubAgent):
    return asyncio.run(WorkflowCommand().execute(args, agent))


def _run_dirs(workspace: Path) -> list[Path]:
    root = workspace / ".docs"
    if not root.is_dir():
        return []
    return [d for d in root.iterdir() if d.is_dir()]


def test_from_spec_resolves_against_invocation_cwd(tmp_path, monkeypatch, capsys):
    """A spec next to the shell prompt must be found, not joined onto the ws."""
    assert not Path(__file__).name == "plan.txt"
    cwd = tmp_path / "cwd"
    workspace = tmp_path / "workspace"
    cwd.mkdir()
    workspace.mkdir()
    (cwd / "plan.txt").write_text("# Spec\nBuild a thing.\n", encoding="utf-8")
    monkeypatch.chdir(cwd)

    with pytest.raises(_StopPipeline):
        _run([".", "--from", "plan.txt"], _StubAgent(workspace))

    out = capsys.readouterr().out
    assert f"[spec] Input: {cwd / 'plan.txt'}" in out
    assert f"[spec] Loaded from {cwd / 'plan.txt'}" in out


def test_from_spec_falls_back_to_workspace(tmp_path, monkeypatch, capsys):
    """When the file is not in the CWD it is still found in the workspace."""
    cwd = tmp_path / "cwd"
    workspace = tmp_path / "workspace"
    cwd.mkdir()
    workspace.mkdir()
    (workspace / "plan.txt").write_text("# Spec\n", encoding="utf-8")
    monkeypatch.chdir(cwd)

    with pytest.raises(_StopPipeline):
        _run([".", "--from", "plan.txt"], _StubAgent(workspace))

    out = capsys.readouterr().out
    assert f"[spec] Input: {workspace / 'plan.txt'}" in out


def test_from_spec_missing_file_is_a_command_error(tmp_path, monkeypatch, capsys):
    """A missing spec prints an actionable error and never raises OSError."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(tmp_path)
    agent = _StubAgent(workspace)

    result = _run([".", "--from", "plan.txt"], agent)

    assert result is True
    out = capsys.readouterr().out
    assert "Spec file not found: plan.txt" in out
    assert "--desc" in out
    # Fails before the LM Studio probe: no LLM spend on a bad input path.
    assert agent.llm.calls == 0
    # And no stray "latest run" folder that would hide the previous run.
    assert _run_dirs(workspace) == []


def test_from_spec_with_spaces_stays_one_path(tmp_path, monkeypatch, capsys):
    """``--from "plan v2.md"`` must not be split at the space."""
    cwd = tmp_path / "cwd"
    workspace = tmp_path / "workspace"
    cwd.mkdir()
    workspace.mkdir()
    spec = cwd / "plan v2.md"
    spec.write_text("# Spec\n", encoding="utf-8")
    monkeypatch.chdir(cwd)

    with pytest.raises(_StopPipeline):
        _run([".", "--from", "plan v2.md"], _StubAgent(workspace))

    out = capsys.readouterr().out
    assert f"[spec] Input: {spec}" in out


def test_split_flag_path_stops_at_a_known_flag():
    """A trailing real flag is never swallowed into the path value."""
    split = WorkflowCommand._split_flag_path("plan v2.md --force")
    assert " ".join(split) == "plan v2.md"
    assert "--force" not in split
    assert WorkflowCommand._split_flag_path("plan.txt") == ["plan.txt"]
    # A value that is already a single token must never be re-split.
    assert WorkflowCommand._split_flag_path("planv2.md") == ["planv2.md"]


def test_resolve_input_file_contract(tmp_path, monkeypatch):
    """Absolute paths pass only when they exist; relative ones are CWD-first."""
    cwd = tmp_path / "cwd"
    workspace = tmp_path / "workspace"
    cwd.mkdir()
    workspace.mkdir()
    spec = cwd / "plan.txt"
    spec.write_text("# Spec\n", encoding="utf-8")
    monkeypatch.chdir(cwd)

    assert WorkflowCommand._resolve_input_file(str(spec), workspace) == str(spec)
    assert WorkflowCommand._resolve_input_file("plan.txt", workspace) == str(spec)
    assert WorkflowCommand._resolve_input_file("nope.txt", workspace) is None
    assert (
        WorkflowCommand._resolve_input_file(str(cwd / "gone.txt"), workspace) is None
    )
