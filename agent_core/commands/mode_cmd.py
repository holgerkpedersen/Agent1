"""Mode command — switch the session between build, plan and propose modes.

Mirrors opencode's mode switching: ``mode`` (or ``mode show``) prints the
active mode, ``mode plan`` / ``mode build`` switch it.  ``propose`` is the
third built-in: read-only like ``plan``, but it asks for the change itself
as a reviewable diff bundle instead of a task plan.  Enforcement lives in
:mod:`agent_core.modes` (schema filtering + executor rejection), so while a
read-only mode is active no file in the workspace can be changed.
"""

from __future__ import annotations

from .base import Command
from agent_core.modes import resolve_agent_mode

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Agent

#: The mode registry: the built-in modes in display order, each with a
#: one-line description and the ``default`` flag on the mode a fresh session
#: starts in.  ``available_modes()`` returns this; the command help, the
#: ``mode show`` listing and the interactive mode picker all render it.
_MODE_REGISTRY: tuple[dict[str, object], ...] = (
    {
        "name": "build",
        "help": "default mode — full toolset (writes allowed)",
        "default": True,
    },
    {
        "name": "plan",
        "help": "read-only research mode — mutating tools are blocked; "
        "ask questions and end with a plan as text",
    },
    {
        "name": "propose",
        "help": "read-only proposal mode — mutating tools are blocked; "
        "deliver the change as a reviewable diff bundle, write nothing",
    },
)


def available_modes() -> list[dict[str, object]]:
    """The mode registry: build, plan and propose, in display order."""
    return [dict(m) for m in _MODE_REGISTRY]


def mode_names() -> list[str]:
    """The registered mode tags (what ``set_mode`` accepts)."""
    return [str(m["name"]) for m in _MODE_REGISTRY]


def _describe(mode: str) -> str:
    return str(next((m["help"] for m in _MODE_REGISTRY if m["name"] == mode), ""))


class ModeCommand(Command):
    """Show or switch the agent's session mode."""

    @property
    def name(self) -> str:
        return "mode"

    @property
    def help_text(self) -> str:
        lines = ["mode [build|plan|propose] - Show or set the session mode"]
        for m in _MODE_REGISTRY:
            lines.append(f"  {m['name']}  {m['help']}")
        lines.append("  Mode is per-session state; a restart returns to build.")
        return "\n".join(lines)

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        if not args or args[0].lower() in ("show", "status"):
            current = resolve_agent_mode(agent)
            print(f"Current mode: {current}")
            print(f"  {_describe(current)}")
            if current in ("plan", "propose"):
                print(
                    "  Read-only: write/edit/run/git/tests/fix/analyze are "
                    "blocked. Switch back with 'mode build'."
                )
            print("Modes: " + ", ".join(mode_names()))
            return True

        requested = args[0].strip().lower()
        if requested in mode_names():
            agent.set_mode(requested)
            getattr(agent, "_snapshot_session_meta", lambda: None)()
            if requested == "plan":
                print(
                    "Mode set to PLAN — read-only. Mutating tools "
                    "(write/edit/run/git/tests/fix/analyze) are blocked for "
                    "the NLP tool loop. Ask your question; end with a plan."
                )
            elif requested == "propose":
                print(
                    "Mode set to PROPOSE — read-only. Mutating tools "
                    "(write/edit/run/git/tests/fix/analyze) are blocked for "
                    "the NLP tool loop. Read what you need; end with a "
                    "reviewable diff bundle — write nothing."
                )
            else:
                print("Mode set to BUILD — full toolset restored.")
        else:
            self.error("Usage: mode [build|plan|propose]")
        return True
