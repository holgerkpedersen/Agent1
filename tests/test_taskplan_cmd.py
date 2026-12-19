"""Tests for ``agent_core/commands/taskplan_cmd.py`` (implementation tasks plan).

Covers the module helpers (``_detect_subpackages`` / ``_collision_scan``,
including their non-directory, empty and unreadable-file branches) and the
whole :class:`TaskplanCommand` command flow: argument validation, output
conflict refusal, missing input, existing ``entities.py`` pickup, the
``.docs/<stamp>`` run-folder path resolution and the verification gate
(decline / confirm / ``--force``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent_core.commands.base import set_autonomous
from agent_core.commands.taskplan_cmd import (
    TaskplanCommand,
    _collision_scan,
    _detect_subpackages,
)


@pytest.fixture(autouse=True)
def _autonomous_decline():
    """Gates auto-DECLINE without stdin (safe default) unless overridden."""
    set_autonomous(True)
    yield
    set_autonomous(None)


def _make_agent(ws: Path, reply: str) -> AsyncMock:
    agent = AsyncMock()
    agent.workspace = str(ws)
    agent.llm.chat = AsyncMock(return_value=reply)
    return agent


def _inputs(ws: Path) -> tuple[Path, Path]:
    analysis = ws / "analysis.md"
    analysis.write_text("# Analysis\n\nstuff\n", encoding="utf-8")
    plan = ws / "plan.md"
    plan.write_text("# Plan\n\nsteps\n", encoding="utf-8")
    return analysis, plan


class TestDetectSubpackages:
    def test_non_directory_returns_empty(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope"
        assert _detect_subpackages(str(missing)) == []

    def test_finds_packages_with_init(self, tmp_path: Path) -> None:
        pkg = tmp_path / "agent_core" / "sub"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        assert _detect_subpackages(str(tmp_path)) == ["agent_core/sub"]

    def test_root_package_uses_workspace_basename(self, tmp_path: Path) -> None:
        root = tmp_path / "myws"
        root.mkdir()
        (root / "__init__.py").write_text("", encoding="utf-8")
        assert _detect_subpackages(str(root)) == ["myws"]

    def test_skips_dot_and_cache_dirs(self, tmp_path: Path) -> None:
        for name in (".docs", ".pytest_cache", "__pycache__"):
            d = tmp_path / name
            d.mkdir()
            (d / "__init__.py").write_text("", encoding="utf-8")
        assert _detect_subpackages(str(tmp_path)) == []


class TestCollisionScan:
    def test_non_directory_returns_empty(self, tmp_path: Path) -> None:
        assert _collision_scan(str(tmp_path / "nope")) == ""

    def test_no_python_definitions_returns_empty(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")
        assert _collision_scan(str(tmp_path)) == ""

    def test_lists_existing_names(self, tmp_path: Path) -> None:
        (tmp_path / "mod.py").write_text(
            "class Widget:\n    pass\n\ndef parse():\n    pass\n",
            encoding="utf-8",
        )
        warning = _collision_scan(str(tmp_path))
        assert "already exist in the project" in warning
        assert "Widget" in warning
        assert "parse" in warning

    def test_unreadable_file_warns_but_keeps_scanning(
        self, tmp_path: Path, capsys
    ) -> None:
        (tmp_path / "bad.py").write_bytes(b"\xff\xfe\x00 not utf-8")
        (tmp_path / "good.py").write_text("def keepme(): ...\n", encoding="utf-8")
        warning = _collision_scan(str(tmp_path))
        assert "Warning: Failed to scan" in capsys.readouterr().out
        assert "keepme" in warning


class TestTaskplanMetadata:
    def test_name_and_help_text(self) -> None:
        cmd = TaskplanCommand()
        assert cmd.name == "taskplan"
        assert cmd.help_text.startswith("taskplan <analysis.md> <plan.md>")
        assert "--force" in cmd.help_text


class TestTaskplanArgumentValidation:
    def test_too_few_args_prints_usage(self, tmp_path: Path, capsys) -> None:
        agent = _make_agent(tmp_path, "never")
        assert asyncio.run(TaskplanCommand().execute([], agent)) is True
        assert "Usage: taskplan" in capsys.readouterr().out
        agent.llm.chat.assert_not_awaited()

    def test_only_force_flags_prints_usage(self, tmp_path: Path, capsys) -> None:
        agent = _make_agent(tmp_path, "never")
        rc = asyncio.run(
            TaskplanCommand().execute(["--force", "--force"], agent)
        )
        assert rc is True
        assert "Usage: taskplan" in capsys.readouterr().out
        agent.llm.chat.assert_not_awaited()


class TestTaskplanOutputGuards:
    def test_output_overwriting_analysis_is_refused(
        self, tmp_path: Path, capsys
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(analysis)], agent
            )
        )
        assert rc is True
        out = capsys.readouterr().out
        assert "Refusing to write tasks" in out
        assert "overwrite input file" in out
        agent.llm.chat.assert_not_awaited()

    def test_existing_output_refused_without_force(
        self, tmp_path: Path, capsys
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        tasks = tmp_path / "tasks.md"
        tasks.write_text("old tasks\n", encoding="utf-8")
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks)], agent
            )
        )
        assert rc is True
        assert "already exists" in capsys.readouterr().out
        assert tasks.read_text(encoding="utf-8") == "old tasks\n"

    def test_existing_output_overwritten_with_force(
        self, tmp_path: Path, capsys
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        (tmp_path / "existing.py").write_text(
            "def parse(): ...\n", encoding="utf-8"
        )
        tasks = tmp_path / "tasks.md"
        tasks.write_text("old tasks\n", encoding="utf-8")
        agent = _make_agent(tmp_path, "1. `existing.py` — extend parser\n")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks), "--force"], agent
            )
        )
        assert rc is True
        assert "Tasks written to" in capsys.readouterr().out
        assert "Implementation Tasks" in tasks.read_text(encoding="utf-8")

    def test_missing_analysis_file_reports_not_found(
        self, tmp_path: Path, capsys
    ) -> None:
        plan = tmp_path / "plan.md"
        plan.write_text("# Plan\n", encoding="utf-8")
        agent = _make_agent(tmp_path, "never")
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(tmp_path / "ghost.md"), str(plan)], agent
            )
        )
        assert rc is True
        assert "File not found" in capsys.readouterr().out
        agent.llm.chat.assert_not_awaited()


class TestTaskplanPromptAssembly:
    def test_existing_entities_py_is_inlined(self, tmp_path: Path) -> None:
        analysis, plan = _inputs(tmp_path)
        (tmp_path / "entities.py").write_text(
            "class Marker:\n    pass\n", encoding="utf-8"
        )
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        asyncio.run(
            TaskplanCommand().execute([str(analysis), str(plan)], agent)
        )
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "class Marker:" in prompt
        assert "No entities.py found" not in prompt

    def test_missing_entities_py_is_announced(self, tmp_path: Path) -> None:
        analysis, plan = _inputs(tmp_path)
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        asyncio.run(
            TaskplanCommand().execute([str(analysis), str(plan)], agent)
        )
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "No entities.py found" in prompt

    def test_detected_subpackage_is_used_as_path_rule(
        self, tmp_path: Path
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        pkg = tmp_path / "alpha" / "beta"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        asyncio.run(
            TaskplanCommand().execute([str(analysis), str(plan)], agent)
        )
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "New files MUST use a sub-package prefix" in prompt
        assert "`alpha/beta/`" in prompt

    def test_fallback_packages_when_none_detected(self, tmp_path: Path) -> None:
        analysis, plan = _inputs(tmp_path)
        agent = _make_agent(tmp_path, "1. `a.py` — new\n")
        asyncio.run(
            TaskplanCommand().execute([str(analysis), str(plan)], agent)
        )
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "(`agent_core`, `agent1`, `src/agent1/`)" in prompt

    def test_collision_warning_lists_existing_names(
        self, tmp_path: Path
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        (tmp_path / "mod.py").write_text(
            "def handle(): ...\n", encoding="utf-8"
        )
        agent = _make_agent(tmp_path, "1. `mod.py` — update\n")
        asyncio.run(
            TaskplanCommand().execute([str(analysis), str(plan)], agent)
        )
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "already exist in the project" in prompt
        assert "handle" in prompt


class TestTaskplanRunFolderResolution:
    def test_docs_run_folder_uses_workspace_for_scan(
        self, tmp_path: Path, capsys
    ) -> None:
        run_dir = tmp_path / ".docs" / "20250101-000000"
        run_dir.mkdir(parents=True)
        (tmp_path / "ws_mod.py").write_text(
            "def ws_handle(): ...\n", encoding="utf-8"
        )
        analysis = run_dir / "analysis.md"
        analysis.write_text("# Analysis\n", encoding="utf-8")
        plan = run_dir / "plan.md"
        plan.write_text("# Plan\n", encoding="utf-8")
        agent = _make_agent(tmp_path, "1. `ws_mod.py` — update\n")

        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), "tasks.md"], agent
            )
        )
        assert rc is True
        out = capsys.readouterr().out
        assert "Tasks written to" in out
        # Bare "tasks.md" stays in the run folder beside its inputs.
        assert (run_dir / "tasks.md").is_file()
        prompt = agent.llm.chat.await_args.args[0][1]["content"]
        assert "ws_handle" in prompt  # scanned the workspace, not .docs


class TestTaskplanVerificationGate:
    @pytest.fixture()
    def flagged_setup(self, tmp_path: Path):
        analysis, plan = _inputs(tmp_path)
        agent = _make_agent(tmp_path, "1. `ghost.py` — extend handler\n")
        tasks = tmp_path / "tasks.md"
        return analysis, plan, tasks, agent

    def test_declined_flagged_output_is_not_written(
        self, flagged_setup, capsys
    ) -> None:
        analysis, plan, tasks, agent = flagged_setup
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks)], agent
            )
        )
        assert rc is True
        assert "Halted" in capsys.readouterr().out
        assert not tasks.exists()

    def test_confirmed_flagged_output_is_written_with_report(
        self, flagged_setup, capsys, monkeypatch
    ) -> None:
        analysis, plan, tasks, agent = flagged_setup
        monkeypatch.setattr(
            "agent_core.commands.taskplan_cmd.auto_choice", lambda *a, **k: "y"
        )
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks)], agent
            )
        )
        assert rc is True
        out = capsys.readouterr().out
        assert "Halted" not in out
        content = tasks.read_text(encoding="utf-8")
        assert content.startswith("# Implementation Tasks")
        assert "Verification Report" in content

    def test_force_writes_flagged_output_without_prompting(
        self, flagged_setup, capsys, monkeypatch
    ) -> None:
        analysis, plan, tasks, agent = flagged_setup

        def _boom(*_a, **_k):
            raise AssertionError("auto_choice must not be consulted with --force")

        monkeypatch.setattr(
            "agent_core.commands.taskplan_cmd.auto_choice", _boom
        )
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks), "--force"], agent
            )
        )
        assert rc is True
        assert "Tasks written to" in capsys.readouterr().out
        assert "Verification Report" in tasks.read_text(encoding="utf-8")

    def test_clean_output_has_no_report_and_no_prompt(
        self, tmp_path: Path, capsys, monkeypatch
    ) -> None:
        analysis, plan = _inputs(tmp_path)
        (tmp_path / "existing.py").write_text(
            "def parse(): ...\n", encoding="utf-8"
        )
        tasks = tmp_path / "tasks.md"
        agent = _make_agent(tmp_path, "1. `existing.py` — extend parser\n")

        def _boom(*_a, **_k):
            raise AssertionError("auto_choice must not be consulted when clean")

        monkeypatch.setattr(
            "agent_core.commands.taskplan_cmd.auto_choice", _boom
        )
        rc = asyncio.run(
            TaskplanCommand().execute(
                [str(analysis), str(plan), str(tasks)], agent
            )
        )
        assert rc is True
        assert "Tasks written to" in capsys.readouterr().out
        content = tasks.read_text(encoding="utf-8")
        assert "Verification Report" not in content
        assert content.startswith("# Implementation Tasks")
