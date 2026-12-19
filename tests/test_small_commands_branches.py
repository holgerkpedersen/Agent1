"""Branch tests for the small REPL commands.

``read``, ``search``, ``run``, ``mode``, ``git`` and ``propose`` are thin
front-ends, but each still owns a user-visible contract:

* a missing argument must print usage and keep the REPL alive (``True``),
* ``help_text`` is what ``help`` prints, so it must name the command,
* ``run --timeout`` must reject a non-numeric value instead of silently
  falling back to a shorter default,
* ``mode build`` must confirm the switch on stdout.

``search_cmd``'s whole ``execute`` body was untested (53% coverage), as were
the usage guards of ``read`` and ``run``'s bad ``--timeout`` value.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_core.commands.git_cmd import GitCommand
from agent_core.commands.mode_cmd import ModeCommand
from agent_core.commands.propose_cmd import ProposeCommand
from agent_core.commands.read_cmd import ReadCommand
from agent_core.commands.run_cmd import RunCommand
from agent_core.commands.search_cmd import SearchCommand


class TestReadCommand:
    def test_missing_argument_prints_usage_and_continues(self, capsys) -> None:
        ok = asyncio.run(ReadCommand().execute([], SimpleNamespace()))
        assert ok is True
        assert "Error: Usage: read <path>" in capsys.readouterr().out

    def test_reads_and_prints_file(self, capsys) -> None:
        seen: list[str] = []

        class FakeAgent:
            async def read_file(self, path):
                seen.append(path)
                return "file body"

        ok = asyncio.run(ReadCommand().execute(["notes.md"], FakeAgent()))
        assert ok is True
        assert seen == ["notes.md"]
        assert "file body" in capsys.readouterr().out

    def test_help_text(self) -> None:
        assert ReadCommand().help_text.startswith("read <path>")


class TestSearchCommand:
    def test_missing_argument_prints_usage_and_continues(self, capsys) -> None:
        ok = asyncio.run(SearchCommand().execute([], SimpleNamespace()))
        assert ok is True
        assert "Error: Usage: search <query>" in capsys.readouterr().out

    def test_searches_and_prints_matches(self, capsys) -> None:
        seen: list[str] = []

        class FakeAgent:
            async def search_file(self, query):
                seen.append(query)
                return "a.py:3: match"

        ok = asyncio.run(SearchCommand().execute(["needle"], FakeAgent()))
        assert ok is True
        assert seen == ["needle"]
        assert "a.py:3: match" in capsys.readouterr().out

    def test_help_text(self) -> None:
        assert SearchCommand().help_text.startswith("search <query>")


class TestRunCommandAdditionalBranches:
    def test_non_numeric_timeout_is_rejected(self, capsys) -> None:
        class FakeAgent:
            async def _execute_tool_call(self, *a, **k):
                raise AssertionError("must not run a shell command")

        ok = asyncio.run(
            RunCommand().execute(["--timeout", "abc", "echo", "hi"], FakeAgent())
        )
        assert ok is True
        out = capsys.readouterr().out
        assert "Error: --timeout expects seconds (a number)." in out

    def test_timeout_without_value_is_rejected(self, capsys) -> None:
        ok = asyncio.run(RunCommand().execute(["--timeout"], SimpleNamespace()))
        assert ok is True
        assert "--timeout expects seconds" in capsys.readouterr().out

    def test_timeout_flag_without_command_is_rejected(self, capsys) -> None:
        ok = asyncio.run(
            RunCommand().execute(["--timeout", "30"], SimpleNamespace())
        )
        assert ok is True
        assert "run requires a command." in capsys.readouterr().out

    def test_help_text_names_run(self) -> None:
        assert RunCommand().help_text.startswith("run <command>")


class TestModeCommandBuildBranch:
    def test_switching_to_build_confirms_on_stdout(self, capsys) -> None:
        modes: list[str] = []

        class FakeAgent:
            def is_plan_mode(self):
                return False

            def set_mode(self, mode):
                modes.append(mode)

        ok = asyncio.run(ModeCommand().execute(["build"], FakeAgent()))
        assert ok is True
        assert modes == ["build"]
        assert "Mode set to BUILD" in capsys.readouterr().out

    def test_show_in_build_mode_prints_current_mode(self, capsys) -> None:
        class FakeAgent:
            def is_plan_mode(self):
                return False

        ok = asyncio.run(ModeCommand().execute([], FakeAgent()))
        assert ok is True
        out = capsys.readouterr().out
        assert "Current mode: build" in out
        assert "Read-only" not in out

    def test_help_text_lists_both_modes(self) -> None:
        text = ModeCommand().help_text
        assert "build" in text
        assert "plan" in text

    def test_show_in_plan_mode_prints_read_only_banner(
        self, capsys
    ) -> None:
        class FakeAgent:
            def is_plan_mode(self):
                return True

        ok = asyncio.run(ModeCommand().execute(["show"], FakeAgent()))
        assert ok is True
        out = capsys.readouterr().out
        assert "Current mode: plan" in out
        assert "Read-only" in out
        assert "Switch back with 'mode build'" in out


class TestGitCommandHelpText:
    def test_help_text_names_git(self) -> None:
        assert GitCommand().help_text.startswith("git <args>")


class TestProposeCommandHelpText:
    def test_help_text_names_propose(self) -> None:
        assert ProposeCommand().help_text.startswith("propose <taskplan.md>")

    def test_execute_injects_propose_flag(self, monkeypatch) -> None:
        from agent_core.commands import propose_cmd

        seen: list[list[str]] = []

        async def fake_execute(self, args, agent):
            seen.append(list(args))
            return True

        monkeypatch.setattr(
            propose_cmd.ImplementCommand, "execute", fake_execute
        )
        ok = asyncio.run(
            ProposeCommand().execute(["taskplan.md"], SimpleNamespace())
        )
        assert ok is True
        assert seen == [["--propose", "taskplan.md"]]

    def test_propose_flag_is_not_duplicated(self, monkeypatch) -> None:
        from agent_core.commands import propose_cmd

        seen: list[list[str]] = []

        async def fake_execute(self, args, agent):
            seen.append(list(args))
            return True

        monkeypatch.setattr(
            propose_cmd.ImplementCommand, "execute", fake_execute
        )
        asyncio.run(
            ProposeCommand().execute(
                ["--propose", "taskplan.md"], SimpleNamespace()
            )
        )
        assert seen == [["--propose", "taskplan.md"]]


class TestCommandNames:
    @pytest.mark.parametrize(
        ("cmd", "expected"),
        [
            (ReadCommand(), "read"),
            (SearchCommand(), "search"),
            (RunCommand(), "run"),
            (ModeCommand(), "mode"),
            (GitCommand(), "git"),
            (ProposeCommand(), "propose"),
        ],
    )
    def test_name(self, cmd, expected) -> None:
        assert cmd.name == expected
