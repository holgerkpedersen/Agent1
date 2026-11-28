"""Regression: the run tool must refuse an UNBOUNDED background launch.

Live incident (Kanban card ``670dfe8d8d1a40b988e60bf5c3e548f8``, 2026-11-13):
the model ran

    cd C:\\Dev\\Kanban && start /b python -m src.agent1.app
        > app.log 2>&1 & echo started

and the machine "stood still for 8 hours".  A detached child is invisible to
the run tool's timeout kill and it inherits the tool's output pipes, so a
later read blocks until the listener exits.

Two guards are pinned here:

* :mod:`agent_core.run_background_guard` — narrow string scan, called from
  ``_nlp_run`` BEFORE any process starts.  Only an unbounded launch is
  refused; the bounded forms that solve the same job still run.
* ``SYSTEM_PROMPT`` — the decision itself, so the model knows the rule
  instead of learning it from a refusal (that is what the card asked for).
"""

from __future__ import annotations

import asyncio

import pytest

import agent as agent_mod
from agent import Agent
from agent_core.handlers import nlp_tools
from agent_core.run_background_guard import (
    listener_launch_refusal,
    unbounded_launch_reason,
)

#: The exact command from the card.  Kept verbatim on purpose: it is the
#: evidence, and it must never stop being refused.
CARD_COMMAND = (
    r"cd C:\Dev\Kanban && start /b python -m src.agent1.app "
    r"> data\agent1-app.log 2>&1 & echo started"
)


# ---------------------------------------------------------------------------
# The scanner
# ---------------------------------------------------------------------------


class TestUnboundedLaunchIsDetected:
    def test_the_card_command_is_refused(self) -> None:
        reason = unbounded_launch_reason(CARD_COMMAND)
        assert reason is not None
        # `start /b` is the culprit, not the `&&` chaining before it.
        assert "start" in reason

    @pytest.mark.parametrize(
        "command",
        [
            "start /b python app.py",
            "START /B python app.py",
            "start python app.py",
            "start /min python app.py",
            "python app.py &",
            "nohup python app.py",
            "setsid python app.py",
            "Start-Process python app.py",
            "Start-Process -FilePath python -ArgumentList app.py",
            r"cd C:\Dev\Kanban && start /b python -m src.agent1.app",
        ],
    )
    def test_detached_shapes_are_refused(self, command: str) -> None:
        assert unbounded_launch_reason(command) is not None

    def test_posix_var_prefix_does_not_hide_the_launcher(self) -> None:
        assert unbounded_launch_reason("FOO=1 nohup ./server") is not None


class TestBoundedFormsStillRun:
    """The fix must not forbid the SANE way to do the same job."""

    @pytest.mark.parametrize(
        "command",
        [
            "start /wait python app.py",
            "Start-Process python app.py -Wait -PassThru",
            "python app.py",
            "timeout 30 python app.py",
            "python -m pytest -q",
            "python -m pytest tests/test_x.py -q --lf",
            r'cd /d C:\Dev\Kanban && python -m pytest tests/test_kanban_sync.py -q',
            "python app.py 2>&1",
            "python app.py > out.log 2>&1",
            "echo hi && python app.py",
            "echo startup && start /wait python app.py",
        ],
    )
    def test_bounded_or_plain_commands_pass(self, command: str) -> None:
        assert unbounded_launch_reason(command) is None

    @pytest.mark.parametrize(
        "command",
        [
            'echo "a & b"',
            "echo 'nohup is a word'",
            'curl "http://localhost:8081/index.html?page=1&size=2"',
            "python -c \"print('x')\"",
        ],
    )
    def test_quoted_text_is_not_mistaken_for_a_launch(self, command: str) -> None:
        assert unbounded_launch_reason(command) is None

    def test_redirect_ampersand_is_not_backgrounding(self) -> None:
        assert unbounded_launch_reason("cmd > log 2>&1") is None

    def test_empty_command_is_not_a_launch(self) -> None:
        assert unbounded_launch_reason("") is None
        assert unbounded_launch_reason("   ") is None


class TestRefusalTextIsActionable:
    """A refusal must teach the bounded replacement, not only say "no"."""

    def test_refusal_names_the_failure_mode_and_the_fix(self) -> None:
        text = listener_launch_refusal(CARD_COMMAND)
        assert text is not None
        assert "UNBOUNDED" in text
        assert "start /wait" in text
        assert "-Wait" in text
        assert "670dfe8d" in text  # points at the card/incident
        assert "timeout kill" in text

    def test_no_refusal_for_a_bounded_command(self) -> None:
        assert listener_launch_refusal("python -m pytest -q --lf") is None


# ---------------------------------------------------------------------------
# _nlp_run wiring — the refusal fires BEFORE subprocess.Popen
# ---------------------------------------------------------------------------


class _ExplodingPopen:
    """Popen stand-in that fails the test if it is ever reached."""

    def __init__(self, *args, **kwargs) -> None:  # pragma: no cover - must not run
        raise AssertionError("Popen must not be called for a refused launch")


class TestRunToolRefusesUnboundedLaunch:
    @pytest.fixture()
    def bot(self) -> Agent:
        return Agent(workspace=".")

    def test_run_refuses_the_card_command_and_never_spawns(
        self,
        bot: Agent,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(nlp_tools.subprocess, "Popen", _ExplodingPopen)

        async def go() -> str:
            return await bot._nlp_run({"command": CARD_COMMAND, "timeout": 15})

        out = asyncio.run(go())
        assert out.startswith("Error: refused")
        assert "UNBOUNDED" in out
        assert "start /wait" in out

    def test_run_refuses_a_trailing_ampersand(
        self,
        bot: Agent,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(nlp_tools.subprocess, "Popen", _ExplodingPopen)

        async def go() -> str:
            return await bot._nlp_run({"command": "python app.py &", "timeout": 15})

        out = asyncio.run(go())
        assert out.startswith("Error: refused")

    def test_bounded_launch_still_reaches_the_process_layer(
        self,
        bot: Agent,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`start /wait` is the replacement, so it must still execute."""
        launched: list[object] = []

        class _FakeProc:
            returncode = 0

            def __init__(self, *args, **kwargs) -> None:
                launched.append(args or kwargs)

            def communicate(self, timeout=None):
                return ("ok", "")

        monkeypatch.setenv("AGENT_RUN_SANDBOX", "dev")
        monkeypatch.setattr(nlp_tools.subprocess, "Popen", _FakeProc)

        async def go() -> str:
            return await bot._nlp_run(
                {"command": "start /wait python app.py", "timeout": 30}
            )

        out = asyncio.run(go())
        assert launched, "bounded launch was refused instead of executed"
        assert "refused" not in out.lower()


# ---------------------------------------------------------------------------
# The decision lives in the system prompt (what the card asked for)
# ---------------------------------------------------------------------------


class TestSystemPromptCarriesTheDecision:
    def test_prompt_forbids_processes_that_outlive_the_turn(self) -> None:
        text = agent_mod._SYSTEM_PROMPT
        assert "outlives the turn" in text

    @pytest.mark.parametrize(
        "needle",
        ["start /b", "start /wait", "-Wait", "nohup", "Start-Process"],
    )
    def test_prompt_names_the_forbidden_and_the_bounded_shapes(
        self,
        needle: str,
    ) -> None:
        assert needle in agent_mod._SYSTEM_PROMPT

    def test_prompt_requires_escalating_a_real_daemon(self) -> None:
        text = agent_mod._SYSTEM_PROMPT.lower()
        assert "daemon" in text
        assert "outside the agent" in text

    def test_prompt_mentions_the_run_tool_enforces_it(self) -> None:
        assert "`run` enforces this" in agent_mod._SYSTEM_PROMPT
