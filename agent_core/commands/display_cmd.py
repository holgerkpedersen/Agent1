"""Display-mode command for agent interactive mode."""

from .base import Command

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Agent


#: The ``--calls`` flag toggles per-call visibility INSIDE the INTENT
#: transcript.  INTENT is human language only by design (it says what the agent
#: intends, never which tool implements it), so the ``[tool]`` line is opt-in.
_CALLS_FLAGS = frozenset({"--calls", "calls", "--show-calls"})

#: ``--no-calls`` is the explicit way back to the documented default.
_NO_CALLS_FLAGS = frozenset({"--no-calls", "no-calls", "--hide-calls"})

_ENV_KEY = "AGENT_INTENT_CALLS"


class DisplayCommand(Command):
    """Show and set the REPL display mode (verbose|clean|quiet)."""

    @property
    def name(self) -> str:
        return "display"

    @property
    def help_text(self) -> str:
        return (
            "display [verbose|normal|clean|quiet|intent] [--calls|--no-calls] "
            "- Show/set NLP output verbosity"
        )

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        from agent_core.config import AgentDisplayMode, load_agent_settings

        env_path = ".env"

        modes = {m.value: m for m in AgentDisplayMode}

        # ``--calls`` / ``--no-calls`` may appear on their own (toggle the
        # current mode's call visibility) or next to a mode name.  Split them
        # out first so mode parsing stays exactly as before.
        argv = [str(a).strip() for a in args if str(a).strip()]
        calls_requested: bool | None = None
        positional: list[str] = []
        for token in argv:
            lowered = token.lower()
            if lowered in _CALLS_FLAGS:
                calls_requested = True
            elif lowered in _NO_CALLS_FLAGS:
                calls_requested = False
            else:
                positional.append(token)

        try:
            settings = load_agent_settings()
            current = settings.display_mode
            current_calls = bool(getattr(settings, "intent_show_calls", False))
        except Exception:
            import os as _os

            raw = _os.environ.get("AGENT_DISPLAY_MODE", "").strip().lower() or "verbose"
            try:
                current = AgentDisplayMode(raw)
            except ValueError:
                current = AgentDisplayMode.VERBOSE
            current_calls = _os.environ.get(_ENV_KEY, "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )

        if not positional:
            print(f"Display mode is '{current.value}'.")
            if current is AgentDisplayMode.INTENT:
                state = "on" if current_calls else "off"
                print(
                    f"Intent calls are {state} (toggle with "
                    "'display intent --calls' / '--no-calls')."
                )
            print(
                "Options: verbose (every call + result), normal (opencode-style "
                "chat: thoughts, plain actions and evidence only), clean (reason "
                "per call, summarized results), quiet (no tool lines — the model "
                "narrates a plan up front and a Markdown summary at the end), "
                "intent (model's intent + planned calls before each LLM round's "
                "tools run; add --calls to also print each call)."
            )
            if calls_requested is not None:
                # Bare flag with no mode: persist the toggle for the CURRENT
                # mode instead of silently ignoring it (the mode is unchanged).
                self._persist(env_path, current.value, calls_requested)
                print(
                    f"Intent call lines turned "
                    f"{'on' if calls_requested else 'off'} (persisted to .env)."
                )
            return True

        requested = str(positional[0]).strip().lower()
        if requested not in modes:
            print(f"Unknown mode '{requested}'. Options: {', '.join(modes)}")
            return False

        self._persist(env_path, requested, calls_requested)
        print(f"Display mode set to '{requested}' (persisted to .env).")
        if calls_requested is not None:
            print(
                f"Intent call lines turned "
                f"{'on' if calls_requested else 'off'} (persisted to .env)."
            )
        elif requested == AgentDisplayMode.INTENT.value:
            state = "on" if current_calls else "off"
            print(f"Intent calls are {state} (toggle with '--calls').")
        return True

    def _persist(
        self,
        env_path: str,
        requested: str,
        calls_requested: bool | None,
    ) -> None:
        """Write the display mode (and optionally the calls toggle) to ``.env``.

        Rewriting the whole file in place keeps unrelated lines intact and
        replaces an existing key rather than appending a duplicate.
        """
        import os as _os

        lines: list[str] = []
        if _os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as ef:
                lines = ef.readlines()
        found = False
        with open(env_path, "w", encoding="utf-8") as ef:
            for line in lines:
                if line.startswith("AGENT_DISPLAY_MODE="):
                    ef.write(f"AGENT_DISPLAY_MODE={requested}\n")
                    found = True
                else:
                    ef.write(line)
            if not found:
                ef.write(
                    f"\n# NLP output verbosity "
                    f"(verbose|normal|clean|quiet|intent)\nAGENT_DISPLAY_MODE={requested}\n"
                )
        if calls_requested is not None:
            self._persist_calls(env_path, calls_requested)

    def _persist_calls(self, env_path: str, enabled: bool) -> None:
        """Set/replace ``AGENT_INTENT_CALLS`` in ``.env`` (no duplicates)."""
        import os as _os

        value = "1" if enabled else "0"
        lines: list[str] = []
        if _os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as ef:
                lines = ef.readlines()
        found = False
        with open(env_path, "w", encoding="utf-8") as ef:
            for line in lines:
                if line.startswith(f"{_ENV_KEY}="):
                    ef.write(f"{_ENV_KEY}={value}\n")
                    found = True
                else:
                    ef.write(line)
            if not found:
                ef.write(
                    f"\n# Print a [tool] line per call inside the INTENT "
                    f"transcript\n{_ENV_KEY}={value}\n"
                )
