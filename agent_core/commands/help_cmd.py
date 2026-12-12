"""Help command for agent interactive mode.

``help`` reads the *live* REPL registry.  It used to keep a hand-written copy
of ``agent_core.cli.interactive._register_commands`` — a second list that
silently fell behind (``habits`` and ``issue`` were dispatchable but missing
from ``help``).  :func:`_repl_registry` imports the real builder instead, so
one registration point feeds the banner, ``help`` and dispatch alike.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from agent import Agent
    from .registry import CommandRegistry


def _repl_registry() -> "CommandRegistry | None":
    """Build the REPL's own registry, or ``None`` when that import fails.

    Imported lazily: ``agent_core.cli.interactive`` imports the command
    classes (including this one) through ``agent_core.bootstrap``, so a
    module-level import here would close the cycle.
    """
    try:
        from agent_core.cli.interactive import _build_registry

        return _build_registry()
    except Exception:  # pragma: no cover - broken optional dependency
        return None


class HelpCommand(Command):
    """Show all available commands with their help text."""

    @property
    def name(self) -> str:
        return "help"

    @property
    def help_text(self) -> str:
        return (
            "help [command] - List all commands or show details for a specific command"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        registry = _repl_registry()
        if registry is None:  # pragma: no cover - defensive
            print(
                "Command help is unavailable: the command registry failed to "
                "load. Run `doctor` to inspect the environment."
            )
            return True

        if not args:
            self._list_commands(registry)
        else:
            self._show_command(registry, args[0].lower())
        return True

    def _list_commands(self, registry: "CommandRegistry") -> None:
        """Print every command grouped by area (the banner points here)."""
        from agent_core.commands.catalog import COMMAND_GROUPS, grouped_rows
        from agent_core.rich_render import render_command_table

        render_command_table(grouped_rows(registry), groups=COMMAND_GROUPS)
        print()
        print("  `help <command>` shows one command in full.")

    def _show_command(self, registry: "CommandRegistry", cmd_name: str) -> None:
        """Print one command's full text, or suggest a near match."""
        cmd = registry.get(cmd_name)
        if cmd is not None:
            from agent_core.rich_render import render_command_detail

            render_command_detail(cmd.name, list(cmd.help_text.splitlines()))
            return

        import difflib

        matches = difflib.get_close_matches(
            cmd_name, sorted(registry.names()), n=3, cutoff=0.6
        )
        if matches:
            print(f"Unknown command '{cmd_name}'. Did you mean:")
            for match in matches:
                matched = registry.get(match)
                synopsis = (
                    matched.help_text.splitlines()[0].strip() if matched else ""
                )
                print(f"  {match:<25} {synopsis}")
            return
        print(f"Unknown command '{cmd_name}'. Type 'help' for all commands.")
