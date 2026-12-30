"""Regression tests for reading the session mode off an agent.

Two defects this locks down:

1. New code read ``agent.mode`` directly, so a test double (or any caller)
   that only implements the ``is_plan_mode()`` predicate silently rendered
   as ``build`` — a plan-mode prompt came out green and ``mode show``
   reported ``Current mode: build``.
2. ``AgentCore.mode`` only existed as an instance attribute assigned in
   ``__init__``, so an agent built with ``Agent.__new__`` (as several tests
   do) raised ``AttributeError`` from ``is_plan_mode()``.
"""

from __future__ import annotations

import asyncio
import datetime

import pytest

from agent_core.commands.mode_cmd import ModeCommand
from agent_core.modes import (
    MODE_BUILD,
    MODE_PLAN,
    MODE_PROPOSE,
    current_mode,
    resolve_agent_mode,
)

NOW = datetime.datetime(2025, 1, 2, 3, 4)


class _PredicateOnlyAgent:
    """Agent double with NO ``mode`` attribute — only the predicates."""

    def __init__(self, plan: bool = False, propose: bool = False) -> None:
        self._plan = plan
        self._propose = propose

    def is_plan_mode(self) -> bool:
        return self._plan

    def is_propose_mode(self) -> bool:
        return self._propose


class _ModeAttributeAgent:
    """Agent that carries the explicit ``mode`` tag."""

    def __init__(self, mode: object) -> None:
        self.mode = mode


# ---------------------------------------------------------------------------
# current_mode / resolve_agent_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (MODE_BUILD, MODE_BUILD),
        (MODE_PLAN, MODE_PLAN),
        (MODE_PROPOSE, MODE_PROPOSE),
        ("PLAN", MODE_PLAN),
        ("  propose  ", MODE_PROPOSE),
        (None, MODE_BUILD),
        ("", MODE_BUILD),
        ("   ", MODE_BUILD),
    ],
)
def test_current_mode_normalises(raw: object, expected: str) -> None:
    assert current_mode(raw) == expected


def test_resolve_prefers_the_explicit_mode_attribute() -> None:
    assert resolve_agent_mode(_ModeAttributeAgent(MODE_PLAN)) == MODE_PLAN
    assert resolve_agent_mode(_ModeAttributeAgent(MODE_PROPOSE)) == MODE_PROPOSE
    assert resolve_agent_mode(_ModeAttributeAgent(MODE_BUILD)) == MODE_BUILD


def test_resolve_falls_back_to_the_predicates() -> None:
    assert resolve_agent_mode(_PredicateOnlyAgent(plan=True)) == MODE_PLAN
    assert resolve_agent_mode(_PredicateOnlyAgent(propose=True)) == MODE_PROPOSE
    assert resolve_agent_mode(_PredicateOnlyAgent()) == MODE_BUILD


def test_resolve_treats_unset_mode_attribute_as_absent() -> None:
    # ``AgentCore`` declares ``mode`` as a class attribute, so ``__new__``
    # instances have it — but a double may set it to None/"".
    assert resolve_agent_mode(_ModeAttributeAgent(None)) == MODE_BUILD
    assert resolve_agent_mode(_ModeAttributeAgent("")) == MODE_BUILD


def test_resolve_survives_a_raising_predicate() -> None:
    class _Broken:
        def is_plan_mode(self) -> bool:
            raise RuntimeError("boom")

    assert resolve_agent_mode(_Broken()) == MODE_BUILD


def test_resolve_without_any_interface_reports_build() -> None:
    assert resolve_agent_mode(object()) == MODE_BUILD


# ---------------------------------------------------------------------------
# Partially-constructed agent (Agent.__new__)
# ---------------------------------------------------------------------------


def test_agent_new_reports_build_mode_without_init() -> None:
    from agent import Agent

    agent = Agent.__new__(Agent)  # no __init__
    assert agent.current_mode() == MODE_BUILD
    assert agent.is_plan_mode() is False
    assert agent.is_propose_mode() is False


def test_agent_new_honours_an_explicit_mode_assignment() -> None:
    from agent import Agent

    agent = Agent.__new__(Agent)
    agent.mode = MODE_PROPOSE
    assert agent.current_mode() == MODE_PROPOSE
    assert agent.is_propose_mode() is True
    assert agent.is_plan_mode() is False


# ---------------------------------------------------------------------------
# Consumers: chat prompt + mode command
# ---------------------------------------------------------------------------


def test_chat_prompt_tags_plan_mode_from_a_predicate_only_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.cli.interactive import _build_chat_prompt

    monkeypatch.setattr(
        "agent_core.shell_utils.detect_shell", lambda: "powershell"
    )
    prompt = _build_chat_prompt(_PredicateOnlyAgent(plan=True), "b", NOW)
    assert "[plan]" in prompt
    assert "[build]" not in prompt


def test_chat_prompt_tags_propose_mode_from_the_mode_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.cli.interactive import _build_chat_prompt

    monkeypatch.setattr(
        "agent_core.shell_utils.detect_shell", lambda: "powershell"
    )
    prompt = _build_chat_prompt(_ModeAttributeAgent(MODE_PROPOSE), "b", NOW)
    assert "[propose]" in prompt
    assert "[build]" not in prompt


def test_chat_prompt_stays_build_for_a_plain_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.cli.interactive import _build_chat_prompt

    monkeypatch.setattr(
        "agent_core.shell_utils.detect_shell", lambda: "powershell"
    )
    prompt = _build_chat_prompt(_ModeAttributeAgent(MODE_BUILD), "b", NOW)
    assert "[build]" in prompt


def test_mode_show_uses_the_predicate_when_mode_is_absent(capsys) -> None:
    ok = asyncio.run(ModeCommand().execute(["show"], _PredicateOnlyAgent(plan=True)))
    assert ok is True
    assert "Current mode: plan" in capsys.readouterr().out


def test_mode_show_reports_propose_for_the_mode_attribute(capsys) -> None:
    ok = asyncio.run(
        ModeCommand().execute(["show"], _ModeAttributeAgent(MODE_PROPOSE))
    )
    assert ok is True
    out = capsys.readouterr().out
    assert "Current mode: propose" in out
    assert "Read-only" in out
