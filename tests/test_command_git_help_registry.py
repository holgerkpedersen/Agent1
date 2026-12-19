"""Coverage for the REPL plumbing commands: ``git``, ``help`` and the registry.

Three small modules decide what the user actually sees at the prompt:

* ``agent_core.commands.git_cmd`` — the ``git`` passthrough.  Its guard rails
  (usage on an empty argument list, a missing ``git`` binary, a 60 s timeout,
  the 4 KiB output cap) are the difference between a readable REPL and a hang
  or a flooded terminal.
* ``agent_core.commands.help_cmd`` — ``help <typo>`` must suggest a near match
  instead of silently printing nothing.
* ``agent_core.commands.registry`` — unknown commands answer instead of
  raising, and ``print_help`` lists every command sorted by name.

The ``git`` tests drive ``GitCommand.execute`` with a stand-in ``subprocess``
module so the ProcessLookup/Timeout/empty-output branches run for real; no
git binary and no network are required.
"""

from __future__ import annotations

import asyncio
import subprocess
import types

import pytest

from agent_core.commands.base import Command
from agent_core.commands.git_cmd import GitCommand, _truncate
from agent_core.commands.help_cmd import HelpCommand
from agent_core.commands.registry import CommandRegistry


class _StubCommand(Command):
    """Minimal command with a caller-chosen name and help text."""

    def __init__(self, name: str = "stub", help_text: str = "stub help") -> None:
        self._name = name
        self._help_text = help_text

    @property
    def name(self) -> str:
        return self._name

    @property
    def help_text(self) -> str:
        return self._help_text

    async def execute(self, args, agent) -> bool:
        return True


def _fake_subprocess(monkeypatch: pytest.MonkeyPatch, run) -> None:
    """Replace the module's ``subprocess`` reference with a stand-in.

    ``git_cmd`` does ``import subprocess`` and then calls ``subprocess.run``;
    swapping the module attribute keeps the real ``subprocess`` module (and
    every other test's use of it) untouched.
    """
    from agent_core.commands import git_cmd

    monkeypatch.setattr(
        git_cmd,
        "subprocess",
        types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
    )


def _agent(tmp_path) -> types.SimpleNamespace:
    return types.SimpleNamespace(workspace=str(tmp_path))


# ── git: argument validation ─────────────────────────────────────────────


def test_git_without_arguments_prints_usage(capsys, tmp_path) -> None:
    done = asyncio.run(GitCommand().execute([], _agent(tmp_path)))

    out = capsys.readouterr().out
    assert done is True, "an empty git line keeps the REPL alive"
    assert "Usage: git <args>" in out


def test_git_with_only_whitespace_prints_usage(capsys, tmp_path) -> None:
    """`git    ` must not be handed to a real subprocess call."""
    done = asyncio.run(GitCommand().execute(["   ", "\t"], _agent(tmp_path)))

    assert done is True
    assert "Usage: git <args>" in capsys.readouterr().out


# ── git: subprocess failure paths ────────────────────────────────────────


def test_git_missing_binary_reports_and_stops(capsys, tmp_path, monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise FileNotFoundError("git")

    _fake_subprocess(monkeypatch, boom)

    done = asyncio.run(GitCommand().execute(["status"], _agent(tmp_path)))

    assert done is False, "an unusable git must not look like success"
    assert "git executable not found on PATH" in capsys.readouterr().out


def test_git_timeout_reports_the_command(capsys, tmp_path, monkeypatch) -> None:
    def slow(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 60)

    _fake_subprocess(monkeypatch, slow)

    done = asyncio.run(GitCommand().execute(["log", "--oneline"], _agent(tmp_path)))

    out = capsys.readouterr().out
    assert done is False
    assert "timed out after 60s" in out
    assert "git log --oneline" in out, "the user must see what was run"


# ── git: output handling ─────────────────────────────────────────────────


def _completed(stdout: str = "", stderr: str = "", code: int = 0):
    return subprocess.CompletedProcess(["git"], code, stdout, stderr)


def test_git_prints_stderr_when_stdout_is_empty(
    capsys, tmp_path, monkeypatch
) -> None:
    _fake_subprocess(
        monkeypatch,
        lambda *a, **k: _completed(stderr="fatal: not a git repository", code=128),
    )

    done = asyncio.run(GitCommand().execute(["status"], _agent(tmp_path)))

    out = capsys.readouterr().out
    assert done is False, "a non-zero exit code is reported to the caller"
    assert "fatal: not a git repository" in out


def test_git_reports_the_exit_code_when_there_is_no_output(
    capsys, tmp_path, monkeypatch
) -> None:
    _fake_subprocess(monkeypatch, lambda *a, **k: _completed("", "", code=1))

    done = asyncio.run(GitCommand().execute(["diff", "--quiet"], _agent(tmp_path)))

    assert done is False
    assert "(no output, exit code 1)" in capsys.readouterr().out


def test_git_returns_true_on_a_clean_success(
    capsys, tmp_path, monkeypatch
) -> None:
    _fake_subprocess(monkeypatch, lambda *a, **k: _completed("clean\n", ""))

    done = asyncio.run(GitCommand().execute(["status"], _agent(tmp_path)))

    assert done is True
    assert "clean" in capsys.readouterr().out


def test_chatty_git_output_is_capped_with_a_marker() -> None:
    """`git log -p` must not flood the REPL: cap and say how much was cut."""
    long_text = "x" * 5000

    capped = _truncate(long_text)

    assert len(capped) < len(long_text)
    assert capped.endswith("... [truncated 904 more chars]")
    assert _truncate("short") == "short", "short output passes through unchanged"


# ── help: near-match suggestion ──────────────────────────────────────────


def test_help_suggests_a_close_match_for_a_typo(capsys) -> None:
    registry = CommandRegistry()
    registry.register(_StubCommand("memory", "memory [show] - inspect memory"))

    HelpCommand()._show_command(registry, "memori")

    out = capsys.readouterr().out
    assert "Unknown command 'memori'. Did you mean:" in out
    assert "memory" in out
    assert "memory [show] - inspect memory" in out, "the synopsis is shown"


def test_help_without_any_close_match_points_at_help(capsys) -> None:
    registry = CommandRegistry()
    registry.register(_StubCommand("memory", "memory - inspect memory"))

    HelpCommand()._show_command(registry, "zzzzzzzz")

    out = capsys.readouterr().out
    assert "Unknown command 'zzzzzzzz'" in out
    assert "Type 'help' for all commands." in out
    assert "Did you mean" not in out


def test_help_shows_a_known_command(capsys) -> None:
    registry = CommandRegistry()
    registry.register(_StubCommand("memory", "memory [show] - inspect memory"))

    asyncio.run(HelpCommand().execute(["memory"], object()))

    out = capsys.readouterr().out
    assert "memory" in out
    assert "Unknown command" not in out


# ── registry: unknown names and the full listing ─────────────────────────


def test_unknown_command_answers_instead_of_raising(capsys) -> None:
    registry = CommandRegistry()

    done = asyncio.run(registry.execute("nosuch", [], object()))

    out = capsys.readouterr().out
    assert done is True, "an unknown command must not end the REPL"
    assert "Unknown command: nosuch. Type 'help' for commands." in out


def test_print_help_lists_every_command_sorted(capsys) -> None:
    registry = CommandRegistry()
    registry.register(_StubCommand("zeta", "zeta - last alphabetically"))
    registry.register(_StubCommand("alpha", "alpha - first alphabetically"))

    registry.print_help()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Commands:"
    assert lines[1].strip() == "alpha - first alphabetically"
    assert lines[2].strip() == "zeta - last alphabetically"
