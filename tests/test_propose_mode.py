"""Tests for the propose session mode (agent_core/modes.py).

Propose mode is the "proposal" half of the propose plan: the same
read-only guarantee as plan mode, but the deliverable is a reviewed diff
bundle instead of a task plan.  Covered here:

- the mode tag and :func:`is_propose_mode`
- :data:`PROPOSE_MODE_TOOLS` membership (plan-mode set is the base)
- schema filtering (only the allowlist is offered to the model)
- executor-level rejection of write/edit/run/git/tests/fix (own message)
- the prompt text (system suffix + per-turn note)
- Agent session state + ``mode`` command wiring + registry reporting
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import Agent
from agent_core.commands.mode_cmd import ModeCommand
from agent_core.modes import (
    MODE_BUILD,
    MODE_PLAN,
    MODE_PROPOSE,
    PLAN_MODE_TOOLS,
    PROPOSE_MODE_TOOLS,
    check_tool_allowed,
    filter_tool_schemas,
    is_plan_mode,
    is_propose_mode,
    plan_mode_system_suffix,
    propose_mode_system_suffix,
    propose_mode_turn_note,
)
from agent_core.tool_schemas import NLP_TOOL_NAMES

#: Tools that can mutate the workspace — every one of them must be rejected
#: while propose mode holds (the whole point of the mode).
MUTATING_TOOLS = ("write", "edit", "run", "git", "tests", "fix")


@pytest.fixture()
def agent() -> Agent:
    return Agent(workspace=".")


# ---------------------------------------------------------------------------
# Mode tag
# ---------------------------------------------------------------------------


def test_mode_tag_values() -> None:
    assert MODE_PROPOSE == "propose"
    assert MODE_PROPOSE not in (MODE_BUILD, MODE_PLAN)


def test_is_propose_mode_is_exact_match() -> None:
    assert is_propose_mode(MODE_PROPOSE) is True
    assert is_propose_mode(MODE_BUILD) is False
    assert is_propose_mode(MODE_PLAN) is False
    assert is_propose_mode("") is False


def test_propose_mode_is_not_plan_mode() -> None:
    # The two read-only modes stay distinct (own messages, own allowlists).
    assert is_plan_mode(MODE_PROPOSE) is False
    assert is_propose_mode(MODE_PLAN) is False


# ---------------------------------------------------------------------------
# Allowlist membership
# ---------------------------------------------------------------------------


def test_propose_tools_is_frozenset() -> None:
    assert isinstance(PROPOSE_MODE_TOOLS, frozenset)


def test_propose_tools_is_the_plan_mode_base_set() -> None:
    assert set(PLAN_MODE_TOOLS) <= set(PROPOSE_MODE_TOOLS)


def test_propose_tools_are_all_read_only() -> None:
    assert set(PROPOSE_MODE_TOOLS) <= set(NLP_TOOL_NAMES)
    assert set(PROPOSE_MODE_TOOLS) == set(PLAN_MODE_TOOLS)


def test_propose_tools_include_the_expected_read_only_tools() -> None:
    expected = {
        "search",
        "read",
        "list_files",
        "diff",
        "web_search",
        "arxiv",
        "definitions",
        "references",
        "jev_decide",
        "speculate",
        "read_skill",
        "delegate",
    }
    assert expected == set(PROPOSE_MODE_TOOLS)


# ---------------------------------------------------------------------------
# Schema filtering (what the LLM is offered)
# ---------------------------------------------------------------------------


def test_propose_mode_filters_to_its_allowlist() -> None:
    filtered = filter_tool_schemas(
        [{"function": {"name": n}} for n in NLP_TOOL_NAMES], MODE_PROPOSE
    )
    assert {s["function"]["name"] for s in filtered} == set(PROPOSE_MODE_TOOLS)


@pytest.mark.parametrize("tool", MUTATING_TOOLS)
def test_propose_mode_schema_filter_hides_mutating_tools(tool: str) -> None:
    filtered = filter_tool_schemas(
        [{"function": {"name": n}} for n in NLP_TOOL_NAMES], MODE_PROPOSE
    )
    assert tool not in {s["function"]["name"] for s in filtered}


def test_build_and_propose_filter_differ() -> None:
    schemas = [{"function": {"name": n}} for n in NLP_TOOL_NAMES]
    assert filter_tool_schemas(schemas, MODE_BUILD) == schemas
    assert len(filter_tool_schemas(schemas, MODE_PROPOSE)) < len(schemas)


# ---------------------------------------------------------------------------
# Executor-level rejection (the choke point)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", MUTATING_TOOLS)
def test_propose_mode_blocks_mutating_tools(tool: str) -> None:
    rejection = check_tool_allowed(tool, MODE_PROPOSE)
    assert rejection is not None
    assert "propose mode" in rejection.lower()
    assert tool in rejection
    # Its own message — not the plan-mode one.
    assert not rejection.startswith("[plan mode]")


@pytest.mark.parametrize("tool", sorted(PROPOSE_MODE_TOOLS))
def test_propose_mode_allows_read_only_tools(tool: str) -> None:
    assert check_tool_allowed(tool, MODE_PROPOSE) is None


def test_propose_rejection_is_case_insensitive() -> None:
    assert check_tool_allowed("WRITE", MODE_PROPOSE) is not None
    assert check_tool_allowed("READ", MODE_PROPOSE) is None


def test_build_mode_never_rejects_under_propose() -> None:
    for tool in NLP_TOOL_NAMES:
        assert check_tool_allowed(tool, MODE_BUILD) is None


# ---------------------------------------------------------------------------
# Agent session state + end-to-end executor behaviour
# ---------------------------------------------------------------------------


def test_agent_can_enter_and_leave_propose_mode(agent: Agent) -> None:
    agent.set_mode(MODE_PROPOSE)
    assert agent.mode == MODE_PROPOSE
    assert is_propose_mode(agent.mode)
    agent.set_mode(MODE_BUILD)
    assert not is_propose_mode(agent.mode)


def test_propose_mode_executor_rejects_write_end_to_end(
    agent: Agent, tmp_path: Path
) -> None:
    target = tmp_path / "must_not_exist.txt"
    agent.set_mode(MODE_PROPOSE)
    result = asyncio.run(
        agent._execute_tool_call("write", {"path": str(target), "content": "nope"})
    )
    assert result.startswith("[propose mode]")
    assert not target.exists()


def test_propose_mode_executor_still_executes_reads(
    agent: Agent, tmp_path: Path
) -> None:
    probe = tmp_path / "probe.txt"
    probe.write_text("readable", encoding="utf-8")
    agent.set_mode(MODE_PROPOSE)
    result = asyncio.run(
        agent._execute_tool_call("read", {"path": str(probe), "offset": 1, "limit": 10})
    )
    assert result == "readable"


# ---------------------------------------------------------------------------
# Steering text
# ---------------------------------------------------------------------------


def test_propose_system_suffix_mentions_mode_and_read_only() -> None:
    suffix = propose_mode_system_suffix()
    assert "PROPOSE" in suffix
    assert "read-only" in suffix.lower()
    assert "REJECTED" in suffix
    assert "mode build" in suffix
    assert "diff" in suffix.lower()


def test_propose_turn_note_states_the_contract() -> None:
    note = propose_mode_turn_note()
    assert "PROPOSE MODE" in note
    assert "change nothing" in note.lower()
    assert "blocked" in note.lower()
    assert "diff" in note.lower()


def test_propose_texts_are_not_plan_texts() -> None:
    assert propose_mode_system_suffix() != plan_mode_system_suffix()


# ---------------------------------------------------------------------------
# Mode command wiring + registry reporting
# ---------------------------------------------------------------------------


def test_mode_command_switches_to_propose(agent: Agent) -> None:
    asyncio.run(ModeCommand().execute(["propose"], agent))
    assert agent.mode == MODE_PROPOSE
    asyncio.run(ModeCommand().execute(["build"], agent))
    assert agent.mode == MODE_BUILD


def test_mode_command_show_reports_propose(agent: Agent, capsys) -> None:
    agent.set_mode(MODE_PROPOSE)
    asyncio.run(ModeCommand().execute(["show"], agent))
    out = capsys.readouterr().out
    assert "propose" in out.lower()


def test_mode_command_help_lists_all_three_modes() -> None:
    help_text = ModeCommand().help_text.lower()
    for mode in ("build", "plan", "propose"):
        assert mode in help_text


def test_mode_registry_reports_build_plan_propose(agent: Agent) -> None:
    """The registry-facing interface reports the three modes."""
    from agent_core.commands.mode_cmd import available_modes

    modes = available_modes()
    assert [m["name"] for m in modes] == ["build", "plan", "propose"]
    assert [m["name"] for m in modes if m.get("default")] == ["build"]


def test_mode_command_rejects_unknown_tag(agent: Agent) -> None:
    asyncio.run(ModeCommand().execute(["stealth"], agent))
    assert agent.mode == MODE_BUILD
