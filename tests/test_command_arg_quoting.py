"""Regression: the REPL tokenizer keeps quotes, so dispatch must drop them.

``run_interactive`` splits a typed line with ``shlex.split(user_input,
posix=False)``.  ``posix=True`` is NOT an option: it eats the backslashes in a
Windows path (``C:\\Dev\\Agent1\\notes.py`` -> ``C:DevAgent1notes.py``).  The
price of ``posix=False`` is that it keeps the quote characters, so
``read "notes.md"`` used to reach :class:`ReadCommand` as ``'"notes.md"'`` —
a filename with literal quotes that no file has.

The normalisation lives at the single dispatch point
(:meth:`CommandRegistry.execute`), and ``run`` opts out because it re-joins
its arguments into a shell string where the quotes still delimit one word.
"""

from __future__ import annotations

import asyncio
import shlex
from typing import TYPE_CHECKING

import pytest

from agent_core.commands.base import Command
from agent_core.commands.doc_paths import strip_quotes
from agent_core.commands.read_cmd import ReadCommand
from agent_core.commands.registry import CommandRegistry
from agent_core.commands.run_cmd import RunCommand

if TYPE_CHECKING:
    from agent import Agent


class _RecordingAgent:
    """Stands in for the Agent: records the argument a command is handed."""

    def __init__(self) -> None:
        self.seen: list[str] = []
        self.shell_command: str | None = None

    async def read_file(self, path: str) -> str:
        self.seen.append(path)
        return f"<contents of {path}>"

    async def _execute_tool_call(self, name: str, args: dict) -> str:
        self.shell_command = args.get("command")
        return "<output>"


class _EchoCommand(Command):
    """Minimal command that records the args the registry delivered."""

    def __init__(self) -> None:
        self.received: list[str] | None = None

    @property
    def name(self) -> str:
        return "echo"

    @property
    def help_text(self) -> str:
        return "echo <args> - echo them back"

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        self.received = list(args)
        return True


def _split(line: str) -> list[str]:
    """Tokenize exactly like the REPL loop does."""
    return shlex.split(line, posix=False)


# ── the tokenizer quirk itself ───────────────────────────────────────────


def test_posix_false_keeps_quotes_and_backslashes():
    """Documents WHY dispatch has to normalise instead of posix=True."""
    assert _split('read "notes.md"') == ["read", '"notes.md"']
    assert _split("read C:\\Dev\\Agent1\\notes.py") == [
        "read",
        "C:\\Dev\\Agent1\\notes.py",
    ]
    # posix=True would destroy the Windows path, which is why it is not used.
    assert shlex.split("read C:\\Dev\\Agent1\\notes.py", posix=True) == [
        "read",
        "C:DevAgent1notes.py",
    ]


# ── the fix, through the real dispatch point ─────────────────────────────


def test_registry_strips_quotes_before_dispatch():
    registry = CommandRegistry()
    command = _EchoCommand()
    registry.register(command)

    asyncio.run(registry.execute("echo", _split('echo "hello world"')[1:], object()))

    assert command.received == ["hello world"]


def test_read_command_receives_an_unquoted_path():
    """End-to-end for the reported symptom: ``read "notes.md"``."""
    registry = CommandRegistry()
    registry.register(ReadCommand())
    agent = _RecordingAgent()

    asyncio.run(registry.execute("read", _split('read "notes.md"')[1:], agent))

    assert agent.seen == ["notes.md"]


@pytest.mark.parametrize("quoted", ['"notes.md"', "'notes.md'"])
def test_both_quote_styles_are_dropped(quoted: str):
    registry = CommandRegistry()
    registry.register(ReadCommand())
    agent = _RecordingAgent()

    asyncio.run(registry.execute("read", [quoted], agent))

    assert agent.seen == ["notes.md"]


def test_unquoted_windows_path_survives_dispatch():
    """The backslashes must not be treated as escapes by the normalisation."""
    registry = CommandRegistry()
    registry.register(ReadCommand())
    agent = _RecordingAgent()
    path = "C:\\Dev\\Agent1\\notes.py"

    asyncio.run(registry.execute("read", _split(f"read {path}")[1:], agent))

    assert agent.seen == [path]


def test_only_one_quote_pair_is_dropped():
    """A value that really is quoted must not lose inner characters."""
    registry = CommandRegistry()
    command = _EchoCommand()
    registry.register(command)

    asyncio.run(registry.execute("echo", ['""inner""'], object()))

    assert command.received == ['"inner"']


# ── the opt-out: commands that forward their args to another parser ──────


def test_run_keeps_its_quotes_because_it_rejoins_a_shell_string():
    """``run python -c "print(1)"`` still has to read as one shell word."""
    registry = CommandRegistry()
    registry.register(RunCommand())
    agent = _RecordingAgent()

    asyncio.run(
        registry.execute("run", _split('run python -c "print(1)"')[1:], agent)
    )

    assert agent.shell_command == 'python -c "print(1)"'


def test_preserve_arg_quotes_defaults_to_false():
    """The safe default is 'strip': a new command needs no boilerplate."""
    assert Command.preserve_arg_quotes is False
    assert _EchoCommand().preserve_arg_quotes is False
    assert RunCommand().preserve_arg_quotes is True


def test_a_duck_typed_command_without_the_attribute_is_still_dispatched():
    """Dispatch must not require the attribute to exist.

    The default lives on ``Command``, but plugin and test commands reach the
    registry without inheriting it.  Reading the attribute directly made
    ``dispatching_arguments`` raise ``AttributeError`` for every one of them.
    """

    class _DuckCommand:
        name = "duck"

        def __init__(self) -> None:
            self.received: list[str] | None = None

        async def execute(self, args, agent) -> bool:
            self.received = list(args)
            return True

    registry = CommandRegistry()
    command = _DuckCommand()
    registry.register(command)

    asyncio.run(registry.execute("duck", ['"hello world"'], object()))

    assert command.received == ["hello world"]


# ── the helper's contract ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('"a b"', "a b"),
        ("'a b'", "a b"),
        ("a b", "a b"),
        ('"a', '"a'),  # unbalanced: untouched
        ("", ""),
        ('"', '"'),  # too short to be a pair
    ],
)
def test_strip_quotes_contract(value: str, expected: str):
    assert strip_quotes(value) == expected
