"""Command registry for dispatching commands."""

from __future__ import annotations
from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from agent import Agent


def _without_quoting(args: list[str]) -> list[str]:
    """Drop one pair of surrounding quotes from each argument.

    The REPL splits a typed line with ``shlex.split(user_input, posix=False)``
    — ``posix=True`` would eat the backslashes in a Windows path — and that
    mode also KEEPS the quote characters.  ``read "notes.md"`` therefore
    arrived as ``['read', '"notes.md"']`` and path-taking commands were handed
    a filename that does not exist.

    Normalising here, at the single dispatch point, spares every command from
    re-implementing it.  Commands that forward their arguments to another
    parser set ``preserve_arg_quotes`` instead.
    """
    from .doc_paths import strip_quotes

    return [strip_quotes(arg) for arg in args]


def dispatching_arguments(command: Command, args: list[str]) -> list[str]:
    """The arguments *command* receives at dispatch.

    Shared by BOTH surfaces that dispatch a command: ``CommandRegistry.execute``
    for the terminal, and the dashboard's offline slash path (``slash.py``),
    which resolves a command and then calls ``command.execute`` itself.  Keeping
    the rule in one function means a quoted argument behaves the same on both,
    instead of each surface re-deciding it.
    """
    # ``getattr`` rather than a plain attribute read: the default lives on
    # ``Command``, but dispatch also sees duck-typed commands (plugins, test
    # doubles) that never inherited it.  Absent means "normalise", which is the
    # behaviour every command had before the attribute existed.
    if getattr(command, "preserve_arg_quotes", False):
        return args
    return _without_quoting(args)


class CommandRegistry:
    """Registry for managing and dispatching commands.

    Follows Open/Closed Principle - new commands can be registered
    without modifying existing code.
    """

    def __init__(self) -> None:
        self._commands: dict[str, Command] = {}

    def register(self, command: Command) -> None:
        """Register a command."""
        self._commands[command.name] = command

    def get(self, name: str) -> Command | None:
        """Get command by name."""
        return self._commands.get(name)

    def names(self) -> set[str]:
        """Names of every registered command (drives REPL dispatch)."""
        return set(self._commands)

    async def execute(self, name: str, args: list[str], agent: "Agent") -> bool:
        """Execute a command by name.

        Returns:
            True to continue REPL, False to exit
        """
        command = self._commands.get(name)
        if command:
            return await command.execute(dispatching_arguments(command, args), agent)
        print(f"Unknown command: {name}. Type 'help' for commands.")
        return True

    def print_help(self) -> None:
        """Print all registered commands."""
        print("Commands:")
        for cmd in sorted(self._commands.values(), key=lambda c: c.name):
            print(f"  {cmd.help_text}")
