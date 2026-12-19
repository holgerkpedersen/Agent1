"""Regression tests for the REPL ``entities`` command (entities_cmd.py).

The suite pins every observable branch of :class:`EntitiesCommand`:

* argument validation (``<2`` positionals, and a lone ``--force``),
* refusal to write the output onto one of its own inputs,
* the "File not found" path when an input cannot be resolved,
* a CLEAN generated doc is written with no verification report appended and
  no confirmation prompt,
* flagged output HALTS in autonomous mode (safe default — nothing written),
* flagged output is written with the Verification Report appended under
  ``--force``,
* a bare output filename lands in the run folder of its sibling input.

The command is the shared gate for generated ``entities.md`` documents, so a
regression here silently publishes unverified Python blocks.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent_core.commands.base import set_autonomous
from agent_core.commands.doc_paths import DOCS_DIR_NAME
from agent_core.commands.entities_cmd import EntitiesCommand
from agent_core.commands.plan_verifier import _REPORT_MARKER

CLEAN_ENTITIES = "```python\nclass Entity:\n    name: str\n```\n"
BROKEN_ENTITIES = "```python\ndef broken(:\n```\n"


@pytest.fixture(autouse=True)
def _autonomous_decline():
    """Gates auto-DECLINE without stdin (safe default)."""
    set_autonomous(True)
    yield
    set_autonomous(None)


def _agent(ws: Path, reply: str) -> AsyncMock:
    agent = AsyncMock()
    agent.workspace = str(ws)
    agent.llm.chat = AsyncMock(return_value=reply)
    return agent


def _inputs(ws: Path) -> tuple[Path, Path]:
    analysis = ws / "analysis.md"
    analysis.write_text("The module uses class Entity.\n", encoding="utf-8")
    plan_md = ws / "plan.md"
    plan_md.write_text("# Plan\n", encoding="utf-8")
    return analysis, plan_md


class TestMetadata:
    def test_name(self) -> None:
        assert EntitiesCommand().name == "entities"

    def test_help_text_documents_usage_and_force(self) -> None:
        help_text = EntitiesCommand().help_text
        assert "entities <analysis.md> <plan.md>" in help_text
        assert "--force" in help_text


class TestArgumentValidation:
    def test_fewer_than_two_args_reports_usage(self, tmp_path: Path, capsys) -> None:
        rc = asyncio.run(
            EntitiesCommand().execute(["analysis.md"], _agent(tmp_path, CLEAN_ENTITIES))
        )
        assert rc is True
        assert "Usage: entities" in capsys.readouterr().out

    def test_no_args_reports_usage(self, tmp_path: Path, capsys) -> None:
        rc = asyncio.run(
            EntitiesCommand().execute([], _agent(tmp_path, CLEAN_ENTITIES))
        )
        assert rc is True
        assert "Usage: entities" in capsys.readouterr().out

    def test_lone_force_flag_reports_usage(self, tmp_path: Path, capsys) -> None:
        """``--force`` alone leaves no positionals — usage, not a crash."""
        rc = asyncio.run(
            EntitiesCommand().execute(["--force"], _agent(tmp_path, CLEAN_ENTITIES))
        )
        assert rc is True
        assert "Usage: entities" in capsys.readouterr().out

    def test_only_force_flags_report_usage(self, tmp_path: Path, capsys) -> None:
        """Two ``--force`` tokens pass the arity check but leave no inputs."""
        rc = asyncio.run(
            EntitiesCommand().execute(
                ["--force", "--force"], _agent(tmp_path, CLEAN_ENTITIES)
            )
        )
        assert rc is True
        assert "Usage: entities" in capsys.readouterr().out


class TestOutputConflict:
    def test_output_equal_to_input_is_refused(self, tmp_path: Path, capsys) -> None:
        analysis, plan_md = _inputs(tmp_path)
        agent = _agent(tmp_path, CLEAN_ENTITIES)
        rc = asyncio.run(
            EntitiesCommand().execute([str(analysis), str(plan_md), str(analysis)],
                                      agent)
        )
        assert rc is True
        out = capsys.readouterr().out
        assert "Refusing to write entities" in out
        # The input document survives untouched, and the LLM is never called.
        assert analysis.read_text(encoding="utf-8") == "The module uses class Entity.\n"
        assert agent.llm.chat.await_count == 0

    def test_existing_output_needs_force(self, tmp_path: Path, capsys) -> None:
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        out_file.write_text("old", encoding="utf-8")
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file)],
                _agent(tmp_path, CLEAN_ENTITIES),
            )
        )
        assert rc is True
        assert "Refusing to write entities" in capsys.readouterr().out
        assert out_file.read_text(encoding="utf-8") == "old"


class TestMissingInput:
    def test_missing_input_reports_file_not_found(self, tmp_path: Path, capsys) -> None:
        _, plan_md = _inputs(tmp_path)
        agent = _agent(tmp_path, CLEAN_ENTITIES)
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(tmp_path / "nope.md"), str(plan_md)], agent
            )
        )
        assert rc is True
        assert "File not found" in capsys.readouterr().out
        assert agent.llm.chat.await_count == 0


class TestWritePaths:
    def test_clean_output_writes_without_report(self, tmp_path: Path, capsys) -> None:
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file)],
                _agent(tmp_path, CLEAN_ENTITIES),
            )
        )
        assert rc is True
        written = out_file.read_text(encoding="utf-8")
        assert written.startswith("# Shared Entities")
        assert "class Entity" in written
        assert _REPORT_MARKER not in written
        assert "Entities written to" in capsys.readouterr().out

    def test_flagged_output_halts_in_autonomous_mode(
        self, tmp_path: Path, capsys
    ) -> None:
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file)],
                _agent(tmp_path, BROKEN_ENTITIES),
            )
        )
        assert rc is True
        assert not out_file.exists()
        assert "Halted" in capsys.readouterr().out

    def test_flagged_output_with_force_writes_report(
        self, tmp_path: Path, capsys
    ) -> None:
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file), "--force"],
                _agent(tmp_path, BROKEN_ENTITIES),
            )
        )
        assert rc is True
        written = out_file.read_text(encoding="utf-8")
        assert "class Entity" not in written
        assert _REPORT_MARKER in written
        assert "UNVERIFIED" in written

    def test_confirmed_prompt_writes_flagged_output(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        """An explicit ``y`` at the gate writes the doc (report appended)."""
        set_autonomous(None)
        monkeypatch.setattr(
            "agent_core.commands.entities_cmd.auto_choice", lambda *a, **k: "y"
        )
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file)],
                _agent(tmp_path, BROKEN_ENTITIES),
            )
        )
        assert rc is True
        assert out_file.is_file()
        assert _REPORT_MARKER in out_file.read_text(encoding="utf-8")

    def test_declined_prompt_writes_nothing(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        set_autonomous(None)
        monkeypatch.setattr(
            "agent_core.commands.entities_cmd.auto_choice", lambda *a, **k: "n"
        )
        analysis, plan_md = _inputs(tmp_path)
        out_file = tmp_path / "entities.md"
        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), str(out_file)],
                _agent(tmp_path, BROKEN_ENTITIES),
            )
        )
        assert rc is True
        assert not out_file.exists()
        assert "Halted" in capsys.readouterr().out


class TestOutputRouting:
    def test_bare_output_name_lands_in_sibling_run_folder(
        self, tmp_path: Path, capsys
    ) -> None:
        """A bare ``entities.md`` stays in the input's ``.docs`` run folder."""
        run_dir = tmp_path / DOCS_DIR_NAME / "2026-01-02_03-04-05"
        run_dir.mkdir(parents=True)
        analysis = run_dir / "analysis.md"
        analysis.write_text("The module uses class Entity.\n", encoding="utf-8")
        plan_md = run_dir / "plan.md"
        plan_md.write_text("# Plan\n", encoding="utf-8")

        rc = asyncio.run(
            EntitiesCommand().execute(
                [str(analysis), str(plan_md), "entities.md"],
                _agent(tmp_path, CLEAN_ENTITIES),
            )
        )
        assert rc is True
        assert (run_dir / "entities.md").is_file()
        # No extra run folder was created for the output.
        assert len(list((tmp_path / DOCS_DIR_NAME).iterdir())) == 1
