"""REPL cleanup command - unreferenced file scan and --delete."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from agent_core.commands.cleanup_cmd import CleanupCommand


class FakeAgent:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = str(workspace)


def _run(args: list[str], agent: FakeAgent) -> None:
    asyncio.run(CleanupCommand().execute(args, agent))


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small workspace: one active root plus one orphaned module."""
    (tmp_path / "project_plan.md").write_text("# Plan\n", encoding="utf-8")
    (tmp_path / "orphan.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr(
        "agent_core.commands.cleanup_cmd.auto_choice",
        lambda prompt, default, auto_default=None: "n",
    )
    return tmp_path


def test_name_and_help_text() -> None:
    cmd = CleanupCommand()
    assert cmd.name == "cleanup"
    assert "cleanup [--delete]" in cmd.help_text
    assert "protected files are skipped" in cmd.help_text


def test_missing_workspace_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run([], FakeAgent(tmp_path / "nope"))
    assert "Workspace not found" in capsys.readouterr().out


def test_scan_lists_unreferenced_files(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Scanning" in out
    assert "Unreferenced files:" in out
    assert "orphan.py" in out
    assert "Total files scanned: 2" in out
    assert "Use --delete to remove them" in out


def test_scan_reports_no_unreferenced_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "project_plan.md").write_text("# Plan\n", encoding="utf-8")
    _run([], FakeAgent(tmp_path))
    out = capsys.readouterr().out
    assert "No unreferenced files found." in out


def test_scan_reads_generated_manifest(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = ws / ".generated_manifest.json"
    manifest.write_text(
        json.dumps({"orphan.py": {"at": "2026-01-01"}}), encoding="utf-8"
    )
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Manifest: 1 previously generated files" in out
    assert "orphan.py" in out
    assert "[generated]" in out


def test_scan_skips_git_and_pycache_trees(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git_dir = ws / ".git"
    git_dir.mkdir()
    (git_dir / "config.json").write_text("{}", encoding="utf-8")
    cache = ws / "__pycache__"
    cache.mkdir()
    (cache / "orphan.cpython-312.json").write_text("{}", encoding="utf-8")
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Total files scanned: 2" in out
    assert "git/config" not in out
    assert "__pycache__" not in out


def test_scan_marks_protected_files(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = ws / "reports"
    reports.mkdir()
    (reports / "traces.json").write_text("{}", encoding="utf-8")
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "reports/traces.json" in out
    assert "[PROTECTED — skipped on delete]" in out
    assert "1 file(s) are PROTECTED" in out


def test_scan_prints_reference_graph(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (ws / "consumer.py").write_text(
        "read('project_plan.md')\n", encoding="utf-8"
    )
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Reference graph (active files):" in out
    assert "project_plan.md <- referenced by: consumer.py" in out


def test_scan_warns_when_a_file_cannot_be_read(
    ws: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self.name == "orphan.py":
            raise OSError("boom")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    _run([], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Warning: could not read orphan.py: boom" in out


def test_scan_handles_reference_cycles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cycle in the reference graph must terminate and stay referenced."""
    (tmp_path / "project_plan.md").write_text("see note.md\n", encoding="utf-8")
    (tmp_path / "note.md").write_text("see project_plan.md\n", encoding="utf-8")
    _run([], FakeAgent(tmp_path))
    out = capsys.readouterr().out
    assert "No unreferenced files found." in out
    assert "Active (referenced): 2" in out


def test_delete_declined_keeps_files(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(["--delete"], FakeAgent(ws))
    assert "Delete cancelled — no files removed." in capsys.readouterr().out
    assert (ws / "orphan.py").exists()


def test_delete_removes_protected_are_skipped(
    ws: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = ws / "reports"
    reports.mkdir()
    (reports / "traces.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "agent_core.commands.cleanup_cmd.auto_choice",
        lambda prompt, default, auto_default=None: "y",
    )
    _run(["--delete"], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "Deleted: 1, skipped protected: 1, failed: 0." in out
    assert not (ws / "orphan.py").exists()
    assert (reports / "traces.json").exists()


def test_delete_reports_failures(
    ws: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "agent_core.commands.cleanup_cmd.auto_choice",
        lambda prompt, default, auto_default=None: "yes",
    )

    def boom(path):  # type: ignore[no-untyped-def]
        raise OSError("locked")

    monkeypatch.setattr(os, "remove", boom)
    _run(["--delete"], FakeAgent(ws))
    out = capsys.readouterr().out
    assert "could not delete orphan.py: locked" in out
    assert "Deleted: 0, skipped protected: 0, failed: 1." in out
    assert (ws / "orphan.py").exists()


def test_delete_prompt_uses_safe_default(
    ws: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake_choice(prompt, default, auto_default=None):  # type: ignore[no-untyped-def]
        seen.append(f"{prompt}|{default}|{auto_default}")
        return "n"

    monkeypatch.setattr("agent_core.commands.cleanup_cmd.auto_choice", fake_choice)
    _run(["--delete"], FakeAgent(ws))
    assert seen and seen[0].endswith("|n|n")
    assert "Delete 1 unreferenced file(s)" in seen[0]
