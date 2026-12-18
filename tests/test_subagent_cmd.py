"""Characterization + regression tests for `subagent` (commands/subagent_cmd.py).

`subagent` is a registered REPL command (cli/interactive.py:286-288) that had NO
test reference at all before this file.  The contract pinned here:

* dispatch: no args -> help text, unknown subcommand -> hint, both return True
  so the REPL keeps running; blank arguments are filtered out;
* ``create``: flag parsing (``--role`` / ``--workspace``), ``--role auto``
  degrades to ``planner`` when no task text is present, an unknown role is
  rejected BEFORE any subagent is spawned, an unknown argument aborts;
* ``run``: the task is the whole tail joined back into one string, a missing
  subagent reports instead of raising, and — the regression this rewrite
  fixed — the subagent's ``respond`` coroutine is ACTUALLY AWAITED;
* ``list`` / ``summary`` / ``reset``: missing-name paths are non-fatal, and
  the turn counter is ``len(conversation) // 2``.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from agent_core.commands.subagent_cmd import SubAgentCommand

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip ANSI colour codes so assertions hold with and without a TTY."""
    return _ANSI_RE.sub("", text)


class _Sub:
    """Stand-in for a SubAgent object."""

    def __init__(self, role_name: str | None = None, conversation=None):
        self.role_name = role_name
        self.mode = "normal"
        self._tools_allowed = {"read_file", "write_file"}
        self._conversation = list(conversation or [])
        self.awaited = False
        self.reset_called = False
        self.last_task: str | None = None

    async def respond(self, task: str) -> str:
        # Only a real await sets this flag.
        await asyncio.sleep(0)
        self.awaited = True
        self.last_task = task
        return f"done: {task}"

    def get_conversation(self):
        return self._conversation

    def get_context_summary(self, max_messages: int = 5) -> str:
        return "Summary header\n  > user said hi\n  < assistant replied\n  plain line"

    def reset(self) -> None:
        self.reset_called = True


class _Agent:
    """Minimal agent stand-in: the command only uses ``_subagents`` + spawn."""

    def __init__(self):
        self._subagents: dict[str, _Sub] = {}
        self.spawn_calls: list[tuple] = []

    def spawn_subagent(self, name, workspace=None, role=None):
        self.spawn_calls.append((name, workspace, role))
        return _Sub(role_name=role)


def _run(args, agent=None):
    agent = agent or _Agent()
    out = asyncio.run(SubAgentCommand().execute(args, agent))
    return out, agent


# ── surface / dispatch ──────────────────────────────────────────────────


def test_name_and_help_text_are_registered():
    cmd = SubAgentCommand()
    assert cmd.name == "subagent"
    assert "subagent roles" in cmd.help_text


def test_no_args_prints_help_and_keeps_running(capsys):
    out, _ = _run([])
    assert out is True
    assert "subagent roles" in _plain(capsys.readouterr().out)


def test_blank_arguments_are_filtered_like_no_args(capsys):
    out, _ = _run(["   ", ""])
    assert out is True
    assert "subagent roles" in _plain(capsys.readouterr().out)


def test_unknown_subcommand_prints_hint_and_keeps_running(capsys):
    out, _ = _run(["bogus"])
    assert out is True
    text = _plain(capsys.readouterr().out)
    assert "Unknown subagent command" in text
    assert "bogus" in text


# ── roles ───────────────────────────────────────────────────────────────


def test_roles_lists_every_role(monkeypatch, capsys):
    import agent_core.subagent_roles as roles

    monkeypatch.setattr(roles, "validate_roles", lambda: [])
    _run(["roles"])
    text = _plain(capsys.readouterr().out)
    assert "Available subagent roles:" in text
    assert any(name in text for name in roles.ROLES)


def test_roles_reports_registry_problems_and_stops(monkeypatch, capsys):
    import agent_core.subagent_roles as roles

    monkeypatch.setattr(roles, "validate_roles", lambda: ["bad role: x"])
    _run(["roles"])
    text = _plain(capsys.readouterr().out)
    assert "Role registry problems" in text
    assert "bad role: x" in text
    assert "Available subagent roles:" not in text


# ── create ──────────────────────────────────────────────────────────────


def test_create_without_name_prints_usage_and_spawns_nothing(capsys):
    _, agent = _run(["create"])
    assert "Usage: subagent create" in _plain(capsys.readouterr().out)
    assert agent.spawn_calls == []


def test_create_with_explicit_role_spawns_and_registers(capsys):
    _, agent = _run(["create", "fix1", "--role", "debugger"])
    text = _plain(capsys.readouterr().out)
    assert agent.spawn_calls == [("fix1", None, "debugger")]
    assert "fix1" in agent._subagents
    assert "Created SubAgent" in text
    assert "Tools:" in text


def test_create_without_role_prints_tip(capsys):
    _, agent = _run(["create", "plain1"])
    text = _plain(capsys.readouterr().out)
    assert "Tip: pass --role" in text
    assert agent.spawn_calls == [("plain1", None, None)]


def test_create_role_auto_degrades_to_planner(capsys):
    _, agent = _run(["create", "w1", "--role", "auto"])
    text = _plain(capsys.readouterr().out)
    assert "No task given for auto-routing" in text
    assert "planner" in text
    assert agent.spawn_calls == [("w1", None, "planner")]


def test_create_with_unknown_role_is_rejected_before_spawn(capsys):
    _, agent = _run(["create", "x1", "--role", "definitely-not-a-role"])
    text = _plain(capsys.readouterr().out)
    assert "Unknown role" in text
    assert agent.spawn_calls == []


def test_create_with_unknown_argument_aborts(capsys):
    _, agent = _run(["create", "y1", "--bogus"])
    assert "Unrecognized argument" in _plain(capsys.readouterr().out)
    assert agent.spawn_calls == []


def test_create_forwards_workspace_flag(capsys):
    _, agent = _run(["create", "w2", "--role", "planner", "--workspace", "C:/tmp/ws"])
    text = _plain(capsys.readouterr().out)
    assert agent.spawn_calls == [("w2", "C:/tmp/ws", "planner")]
    assert "workspace=C:/tmp/ws" in text


# ── run ─────────────────────────────────────────────────────────────────


def test_run_without_task_prints_usage(capsys):
    _run(["run", "w1"])
    assert "Usage: subagent run" in _plain(capsys.readouterr().out)


def test_run_on_missing_subagent_reports_and_keeps_running(capsys):
    out, _ = _run(["run", "ghost", "do", "the", "thing"])
    text = _plain(capsys.readouterr().out)
    assert out is True
    assert "not found" in text
    assert "'ghost'" in text


def test_run_actually_awaits_respond_and_joins_the_task_tail(capsys):
    agent = _Agent()
    agent._subagents["w1"] = _Sub(role_name="planner")
    _run(["run", "w1", "build", "the", "feature"], agent)
    sub = agent._subagents["w1"]
    # Regression: the old version returned the coroutine un-awaited.
    assert sub.awaited is True
    assert sub.last_task == "build the feature"
    text = _plain(capsys.readouterr().out)
    assert "done: build the feature" in text


# ── list / summary / reset ──────────────────────────────────────────────


def test_list_with_no_subagents(capsys):
    _run(["list"])
    assert "No subagents created yet" in _plain(capsys.readouterr().out)


def test_list_counts_turns_as_half_the_conversation(capsys):
    agent = _Agent()
    agent._subagents["a"] = _Sub(role_name="planner", conversation=["m1", "m2"])
    agent._subagents["b"] = _Sub()
    _run(["list"], agent)
    text = _plain(capsys.readouterr().out)
    assert "Active subagents:" in text
    assert "1 turns" in text  # 2 messages // 2
    assert "empty" in text


def test_summary_without_name_prints_usage(capsys):
    _run(["summary"])
    assert "Usage: subagent summary" in _plain(capsys.readouterr().out)


def test_summary_on_missing_subagent_reports(capsys):
    _run(["summary", "ghost"])
    assert "not found" in _plain(capsys.readouterr().out)


def test_summary_prints_the_whole_context_block(capsys):
    agent = _Agent()
    agent._subagents["w1"] = _Sub(role_name="planner")
    _run(["summary", "w1"], agent)
    text = _plain(capsys.readouterr().out)
    assert "Summary header" in text
    assert "user said hi" in text
    assert "assistant replied" in text
    assert "plain line" in text


def test_reset_without_name_prints_usage(capsys):
    _run(["reset"])
    assert "Usage: subagent reset" in _plain(capsys.readouterr().out)


def test_reset_on_missing_subagent_reports(capsys):
    _run(["reset", "ghost"])
    assert "not found" in _plain(capsys.readouterr().out)


def test_reset_clears_the_named_subagent(capsys):
    agent = _Agent()
    agent._subagents["w1"] = _Sub(role_name="planner")
    _run(["reset", "w1"], agent)
    assert agent._subagents["w1"].reset_called is True
    assert "Reset SubAgent" in _plain(capsys.readouterr().out)


# ── route ───────────────────────────────────────────────────────────────


def test_route_without_issue_prints_routing_table(capsys):
    _run(["route"])
    assert capsys.readouterr().out.strip() != ""


def test_route_with_issue_suggests_a_role(capsys):
    _run(["route", "fix", "the", "crashing", "parser"])
    text = _plain(capsys.readouterr().out)
    assert "Suggested role:" in text
    assert "next: subagent create w1 --role" in text


@pytest.mark.parametrize("cmd", ["roles", "list"])
def test_read_only_subcommands_never_spawn(cmd, monkeypatch, capsys):
    import agent_core.subagent_roles as roles

    monkeypatch.setattr(roles, "validate_roles", lambda: [])
    _, agent = _run([cmd])
    assert agent.spawn_calls == []
