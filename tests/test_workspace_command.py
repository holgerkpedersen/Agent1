"""Regression tests for the ``workspace`` REPL command and its guardrail.

The agent used to have exactly one way to aim its tools at another directory:
``paste --workspace``, which is not discoverable and does not tell the model.
:class:`agent_core.commands.workspace_cmd.WorkspaceCommand` makes the root
visible (show), overridable (switch) and reversible (reset), and rebuilds the
system prompt so the WORKSPACE block follows the switch instead of advertising
the previous root for the rest of the session.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from agent_core.commands.workspace_cmd import WorkspaceCommand
from agent_core.workspace import (
    describe_target_divergence,
    describe_workspace_mismatch,
)


@pytest.fixture()
def agent(tmp_path):
    import agent as agent_module

    root = tmp_path / "home"
    root.mkdir()
    return agent_module.Agent(workspace=str(root))


@pytest.fixture()
def target(tmp_path):
    path = tmp_path / "target"
    path.mkdir()
    (path / "pyproject.toml").write_text("[project]\nname='t'\n", encoding="utf-8")
    return path


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _run(cmd: WorkspaceCommand, args, agent) -> bool:
    return asyncio.run(cmd.execute(list(args), agent))


def _effective(agent) -> str:
    from agent_core.handlers.nlp_tools import _effective_ws_dir

    return _effective_ws_dir(agent)


# ── show ────────────────────────────────────────────────────────────────────


def test_show_reports_workspace(agent, capsys) -> None:
    assert _run(WorkspaceCommand(), [], agent) is True
    out = capsys.readouterr().out
    assert "Workspace:" in out
    assert _norm(agent.workspace).split(os.sep)[-1] in out.lower()


def test_show_leaves_workspace_untouched(agent) -> None:
    before = _effective(agent)
    _run(WorkspaceCommand(), ["show"], agent)
    assert _effective(agent) == before


# ── switch ──────────────────────────────────────────────────────────────────


def test_switch_moves_effective_dir(agent, target) -> None:
    assert _run(WorkspaceCommand(), [str(target)], agent) is True
    assert _norm(_effective(agent)) == _norm(target)


def test_switch_rebuilds_prompt_block(agent, target) -> None:
    """The model must be told the NEW root, not the one it booted with."""
    from agent_core.run_utils import WORKSPACE_MARKER

    _run(WorkspaceCommand(), [str(target)], agent)
    content = str(agent._chat_history[0]["content"])
    assert content.count(WORKSPACE_MARKER) == 1
    assert _norm(target) in content.lower()


def test_switch_rejects_missing_dir(agent, tmp_path, capsys) -> None:
    before = _effective(agent)
    assert _run(WorkspaceCommand(), [str(tmp_path / "nope")], agent) is False
    assert "not a directory" in capsys.readouterr().out
    assert _effective(agent) == before


def test_switch_rejects_file(agent, target, capsys) -> None:
    before = _effective(agent)
    file_path = target / "pyproject.toml"
    assert _run(WorkspaceCommand(), [str(file_path)], agent) is False
    assert _effective(agent) == before


# ── reset ───────────────────────────────────────────────────────────────────


def test_reset_returns_to_boot_root(agent, target) -> None:
    boot = _effective(agent)
    _run(WorkspaceCommand(), [str(target)], agent)
    assert _norm(_effective(agent)) == _norm(target)
    assert _run(WorkspaceCommand(), ["reset"], agent) is True
    assert _norm(_effective(agent)) == _norm(boot)


def test_reset_clears_the_override_attribute(agent, target) -> None:
    _run(WorkspaceCommand(), [str(target)], agent)
    _run(WorkspaceCommand(), ["reset"], agent)
    assert agent._nlp_workspace is None


# ── the cwd/workspace mismatch guardrail ────────────────────────────────────


def test_mismatch_silent_when_equal() -> None:
    here = os.getcwd()
    assert describe_workspace_mismatch(here) == ""


def test_mismatch_warns_with_both_paths(tmp_path) -> None:
    warning = describe_workspace_mismatch(str(tmp_path), cwd=os.getcwd())
    assert "working in" in warning
    assert "started from" in warning


def test_mismatch_silent_for_empty_workspace() -> None:
    assert describe_workspace_mismatch("") == ""
    assert describe_workspace_mismatch(None) == ""


def test_mismatch_survives_garbage() -> None:
    assert describe_workspace_mismatch(object()) == ""  # type: ignore[arg-type]


# ── the command-target divergence guardrail ─────────────────────────────────
#
# ``implement`` and ``workflow`` accept their OWN ``--workspace``.  Interpreting
# it silently forked the command's world from the conversation's: the chat kept
# talking about one checkout while files landed in another.


def test_divergence_silent_when_equal(tmp_path) -> None:
    assert describe_target_divergence(str(tmp_path), str(tmp_path)) == ""


def test_divergence_silent_for_same_path_spelled_differently(tmp_path) -> None:
    spelled = str(tmp_path) + os.sep + "."
    assert describe_target_divergence(spelled, str(tmp_path)) == ""


def test_divergence_warns_with_both_roots(tmp_path) -> None:
    chat = tmp_path / "chat"
    other = tmp_path / "other"
    chat.mkdir()
    other.mkdir()
    warning = describe_target_divergence(str(other), str(chat))
    assert str(other) in warning
    assert str(chat) in warning
    assert "chat is working in" in warning


def test_divergence_silent_without_both_sides(tmp_path) -> None:
    assert describe_target_divergence(None, str(tmp_path)) == ""
    assert describe_target_divergence(str(tmp_path), None) == ""
    assert describe_target_divergence("", "") == ""


def test_divergence_survives_garbage() -> None:
    assert describe_target_divergence(object(), "x") == ""  # type: ignore[arg-type]
    assert describe_target_divergence("x", object()) == ""  # type: ignore[arg-type]


def test_implement_warns_when_workspace_forks_from_chat(tmp_path, capsys) -> None:
    """The real ``implement`` parse path must print the divergence warning."""
    from agent_core.commands.implement_cmd import ImplementCommand

    chat = tmp_path / "chat"
    other = tmp_path / "other"
    chat.mkdir()
    other.mkdir()

    class _Stub:
        workspace = str(chat)
        _nlp_workspace = None

    cmd = ImplementCommand()
    # ``--status`` returns before doing any work; the warning is emitted
    # straight after the argument parse, which is what this asserts.
    try:
        asyncio.run(cmd.execute(["--status", "--workspace", str(other)], _Stub()))
    except Exception:  # noqa: BLE001 - the pipeline is not under test here
        pass
    out = capsys.readouterr().out
    assert "chat is working in" in out


# ── ``workspace alias`` — the name half of "which workspace is this?" ───────
#
# The alias table is what turns a name in a prompt ("the Kanban board") into a
# physical root, but it had no user-facing writer: it could only be edited by
# hand in ``~/.agent/workspaces.json``.  These tests pin the subcommand that
# makes it settable, listable and removable from the REPL.


@pytest.fixture()
def alias_file(tmp_path, monkeypatch):
    """Point the alias registry at a throw-away file, never the real one."""
    from agent_core.workspace_identity import ALIAS_FILE_ENV

    target = tmp_path / "workspaces.json"
    monkeypatch.setenv(ALIAS_FILE_ENV, str(target))
    return target


def test_alias_set_persists_and_resolves(alias_file, target, capsys) -> None:
    from agent_core.workspace_identity import resolve_alias

    assert _run(WorkspaceCommand(), ["alias", "shop", str(target)], None) is True
    assert "shop ->" in capsys.readouterr().out
    assert alias_file.is_file()
    assert os.path.normcase(resolve_alias("shop")) == _norm(target)


def test_alias_set_rebuilds_the_prompt(agent, alias_file, target) -> None:
    """The model must see the new alias on the next turn, not the old table."""
    _run(WorkspaceCommand(), ["alias", "shop", str(target)], agent)
    assert "shop" in str(agent._chat_history[0]["content"])


def test_alias_list_marks_the_current_root(agent, alias_file, capsys) -> None:
    _run(WorkspaceCommand(), ["alias", "here", _effective(agent)], agent)
    capsys.readouterr()
    _run(WorkspaceCommand(), ["alias"], agent)
    out = capsys.readouterr().out
    assert "Aliases" in out
    assert "here ->" in out and "<< current" in out


def test_alias_list_accepts_show_and_list(agent, alias_file, capsys) -> None:
    for word in ("show", "list"):
        assert _run(WorkspaceCommand(), ["alias", word], agent) is True
        assert "Aliases" in capsys.readouterr().out


def test_alias_set_rejects_a_missing_directory(alias_file, tmp_path, capsys) -> None:
    from agent_core.workspace_identity import resolve_alias

    ghost = tmp_path / "ghost"
    assert _run(WorkspaceCommand(), ["alias", "ghostset", str(ghost)], None) is False
    assert "Not a directory" in capsys.readouterr().out
    assert resolve_alias("ghostset") == ""


def test_alias_set_requires_a_path(alias_file, capsys) -> None:
    assert _run(WorkspaceCommand(), ["alias", "lonely"], None) is True
    assert "usage:" in capsys.readouterr().out


def test_alias_rm_forgets_the_name_but_not_its_neighbours(
    alias_file, target, tmp_path
) -> None:
    from agent_core.workspace_identity import resolve_alias

    other = tmp_path / "other"
    other.mkdir()
    _run(WorkspaceCommand(), ["alias", "shopa", str(target)], None)
    _run(WorkspaceCommand(), ["alias", "shopb", str(other)], None)
    assert _run(WorkspaceCommand(), ["alias", "rm", "shopa"], None) is True
    assert resolve_alias("shopa") == ""
    assert os.path.normcase(resolve_alias("shopb")) == _norm(other)


def test_alias_rm_unknown_name_reports_it(alias_file, capsys) -> None:
    assert _run(WorkspaceCommand(), ["alias", "rm", "nope"], None) is True
    assert "no alias nope" in capsys.readouterr().out


def test_alias_rm_requires_a_name(alias_file, capsys) -> None:
    assert _run(WorkspaceCommand(), ["alias", "rm"], None) is True
    assert "usage:" in capsys.readouterr().out


def test_alias_does_not_move_the_working_root(agent, alias_file, target) -> None:
    """Naming a root must not switch to it — set and switch stay separate."""
    before = _effective(agent)
    _run(WorkspaceCommand(), ["alias", "shop", str(target)], agent)
    assert _effective(agent) == before


def test_switching_to_an_aliased_root_labels_it(
    agent, alias_file, target, capsys
) -> None:
    _run(WorkspaceCommand(), ["alias", "shop", str(target)], agent)
    capsys.readouterr()
    _run(WorkspaceCommand(), [str(target)], agent)
    out = capsys.readouterr().out
    assert "alias: shop" in out


# ── the alias name/summary pair the registry reads ──────────────────────────


def test_command_advertises_its_name_and_homework() -> None:
    cmd = WorkspaceCommand()
    assert cmd.name == "workspace"
    assert "workspace grant <path>" in cmd.help_text
    assert "workspace alias rm <name>" in cmd.help_text


# ── degraded environments (no agent, broken helpers) ────────────────────────


def test_current_root_is_empty_without_an_agent() -> None:
    """An absent agent degrades to an unmarked listing instead of raising."""
    from agent_core.commands.workspace_cmd import _current_root

    assert _current_root(None) == ""


def test_current_root_survives_a_broken_effective_dir(monkeypatch) -> None:
    from agent_core.commands.workspace_cmd import _current_root
    from agent_core.handlers import nlp_tools

    def _boom(_agent):
        raise RuntimeError("workspace resolution is broken")

    monkeypatch.setattr(nlp_tools, "_effective_ws_dir", _boom)
    assert _current_root(object()) == ""


def test_rebuild_prompt_tolerates_a_failing_refresh() -> None:
    """A rebuild that raises must not turn a saved alias into a crash."""
    from agent_core.commands.workspace_cmd import _rebuild_prompt

    class _Broken:
        def _refresh_system_message(self):
            raise RuntimeError("prompt rebuild failed")

    _rebuild_prompt(_Broken())  # must not raise


def test_rebuild_prompt_is_a_no_op_without_the_hook() -> None:
    from agent_core.commands.workspace_cmd import _rebuild_prompt

    _rebuild_prompt(object())  # no _refresh_system_message -> returns


def test_show_prints_the_git_branch_when_present(agent, tmp_path, capsys) -> None:
    """A real git tree is labelled; the root itself is still reported."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text(
        "ref: refs/heads/feature-x\n", encoding="utf-8"
    )
    _run(WorkspaceCommand(), [str(repo)], agent)
    out = capsys.readouterr().out
    assert "git branch: feature-x" in out


# ── grant subcommands with no session state directory ──────────────────────


@pytest.fixture()
def no_state_dir(monkeypatch):
    """Simulate a session whose state directory cannot be resolved."""
    from agent_core import workspace_grant as wg

    monkeypatch.setattr(wg, "grant_file_for", lambda _agent: "")
    return wg


def test_grant_without_session_state_dir_refuses(no_state_dir, capsys) -> None:
    assert _run(WorkspaceCommand(), ["grant", "."], None) is False
    assert "no session state directory" in capsys.readouterr().out


def test_grants_without_session_state_dir_reports_it(
    no_state_dir, capsys
) -> None:
    assert _run(WorkspaceCommand(), ["grants"], None) is True
    assert "no session state directory" in capsys.readouterr().out


def test_revoke_without_session_state_dir_refuses(no_state_dir, capsys) -> None:
    assert _run(WorkspaceCommand(), ["revoke", "."], None) is False
    assert "no session state directory" in capsys.readouterr().out


def test_revoke_requires_a_target(capsys) -> None:
    assert _run(WorkspaceCommand(), ["revoke"], None) is True
    assert "usage: workspace revoke <path>" in capsys.readouterr().out


def test_revoke_unknown_grant_names_it(agent, grant_file_ws, capsys) -> None:
    assert _run(WorkspaceCommand(), ["revoke", "/nowhere/at/all"], agent) is True
    assert "no grant for /nowhere/at/all" in capsys.readouterr().out


@pytest.fixture()
def grant_file_ws(agent):
    """An active session state dir, so the grant file resolves."""
    from agent_core.session import context as session_context
    from agent_core.session.models import SessionPaths
    from pathlib import Path

    state_dir = Path(agent.workspace + "_state")
    state_dir.mkdir(parents=True, exist_ok=True)
    previous = session_context._ACTIVE_PATHS
    session_context._ACTIVE_PATHS = SessionPaths(
        session_id="test",
        state_dir=state_dir,
        chat_history_path=str(state_dir / "chat_history.json"),
        agent_memory_path=str(state_dir / "agent_memory.json"),
        turn_log_path=str(state_dir / "turn_log.jsonl"),
    )
    try:
        yield state_dir
    finally:
        session_context._ACTIVE_PATHS = previous


# ── alias removal that cannot be saved ─────────────────────────────────────


def test_alias_rm_reports_an_unwritable_store(alias_file, monkeypatch, capsys) -> None:
    """A store that refuses the write is named, not swallowed."""
    from agent_core import workspace_identity as wi

    def _broken(_name):
        raise wi.WorkspaceIdentityError("Cannot write workspaces.json")

    monkeypatch.setattr(wi, "unregister_alias", _broken)
    assert _run(WorkspaceCommand(), ["alias", "rm", "shop"], None) is False
    assert "Cannot write workspaces.json" in capsys.readouterr().out


# ── grant / grants / revoke happy paths ───────────────────────────────────


def test_grant_requires_a_target(capsys) -> None:
    assert _run(WorkspaceCommand(), ["grant"], None) is True
    assert "usage: workspace grant <path>" in capsys.readouterr().out


def test_grant_persists_the_root_for_the_session(
    agent, grant_file_ws, target, capsys
) -> None:
    from agent_core.workspace_grant import load_grants

    assert _run(WorkspaceCommand(), ["grant", str(target)], agent) is True
    out = capsys.readouterr().out
    assert "granted for this session" in out
    grant_file = str(grant_file_ws / "workspace_grants.json")
    assert [g["path"] for g in load_grants(grant_file)] == [str(target)]


def test_grant_is_idempotent_for_the_same_root(
    agent, grant_file_ws, target
) -> None:
    from agent_core.workspace_grant import load_grants

    _run(WorkspaceCommand(), ["grant", str(target)], agent)
    _run(WorkspaceCommand(), ["grant", str(target)], agent)
    grant_file = str(grant_file_ws / "workspace_grants.json")
    assert len(load_grants(grant_file)) == 1


def test_grant_reports_a_missing_directory(
    agent, grant_file_ws, tmp_path, capsys
) -> None:
    missing = str(tmp_path / "nope")
    assert _run(WorkspaceCommand(), ["grant", missing], agent) is False
    out = capsys.readouterr().out
    assert "not a directory" in out
    assert "workspace access unchanged" in out


def test_grants_lists_nothing_when_empty(agent, grant_file_ws, capsys) -> None:
    assert _run(WorkspaceCommand(), ["grants"], agent) is True
    out = capsys.readouterr().out
    assert "No workspace grants for this session." in out


def test_grants_lists_a_granted_root(agent, grant_file_ws, target, capsys) -> None:
    _run(WorkspaceCommand(), ["grant", str(target)], agent)
    capsys.readouterr()
    assert _run(WorkspaceCommand(), ["grants"], agent) is True
    out = capsys.readouterr().out
    assert "Workspace access granted for this session:" in out
    assert str(target) in out


def test_revoke_reports_the_removed_grant(
    agent, grant_file_ws, target, capsys
) -> None:
    from agent_core.workspace_grant import load_grants

    _run(WorkspaceCommand(), ["grant", str(target)], agent)
    capsys.readouterr()
    assert _run(WorkspaceCommand(), ["revoke", str(target)], agent) is True
    assert "revoked" in capsys.readouterr().out
    grant_file = str(grant_file_ws / "workspace_grants.json")
    assert load_grants(grant_file) == []

