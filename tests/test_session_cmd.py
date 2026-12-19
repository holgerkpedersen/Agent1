"""REPL session command."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_core.commands.session_cmd import SessionCommand
from agent_core.session import (
    SessionLock,
    SessionLocked,
    activate_session,
    create_session,
    list_sessions,
    paths_for,
    reset,
)


class FakeAgent:
    def __init__(self) -> None:
        self.session_id = "default"
        self.workspace = "C:/ws"
        self.llm = type("LLM", (), {"model_name": "m"})()
        self._plan = False
        self.switched_to = None

    def is_plan_mode(self) -> bool:
        return self._plan

    def switch_session(self, session_id: str) -> None:
        self.switched_to = session_id
        self.session_id = session_id


@pytest.fixture(autouse=True)
def _session_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENT_SESSION_ROOT", str(tmp_path / "sessions"))
    reset()
    yield
    reset()


def _run(args, agent: FakeAgent) -> None:
    asyncio.run(SessionCommand().execute(args, agent))


def test_list_marks_active_and_free(capsys) -> None:
    create_session("work")
    activate_session("work", workspace="C:/ws")
    agent = FakeAgent()
    agent.session_id = "work"
    _run(["list"], agent)
    out = capsys.readouterr().out
    assert "work" in out
    assert "active" in out


def test_new_creates_and_switches(capsys) -> None:
    agent = FakeAgent()
    _run(["new", "Work Item"], agent)
    assert agent.switched_to == "work-item"
    assert "Created and switched" in capsys.readouterr().out


def test_use_switches_existing() -> None:
    create_session("work")
    agent = FakeAgent()
    _run(["use", "work"], agent)
    assert agent.switched_to == "work"


def test_plan_mode_blocks_mutating_subcommands(capsys) -> None:
    agent = FakeAgent()
    agent._plan = True
    _run(["new", "work"], agent)
    assert agent.switched_to is None
    assert "blocked in plan mode" in capsys.readouterr().out


def test_delete_refuses_active(capsys) -> None:
    create_session("work")
    agent = FakeAgent()
    agent.session_id = "work"
    _run(["delete", "work", "--force"], agent)
    assert "Cannot delete the active session" in capsys.readouterr().out


# ── metadata / dispatch ──────────────────────────────────────────────────


def test_name_and_help_text() -> None:
    cmd = SessionCommand()
    assert cmd.name == "session"
    assert "session [list|current|info <id>" in cmd.help_text
    assert "sessions share the working tree" in cmd.help_text


def test_unknown_subcommand_prints_usage(capsys) -> None:
    _run(["frobnicate"], FakeAgent())
    out = capsys.readouterr().out
    assert "Unknown session subcommand 'frobnicate'." in out
    assert "session [list|current|info <id>" in out


def test_empty_args_defaults_to_list(capsys) -> None:
    _run([], FakeAgent())
    assert "ID" in capsys.readouterr().out


@pytest.mark.parametrize("alias", ["current", "show", "status"])
def test_current_prints_session_details(alias, capsys) -> None:
    agent = FakeAgent()
    _run([alias], agent)
    out = capsys.readouterr().out
    assert "Session:   default" in out
    assert "Model:     m" in out
    assert "Mode:      build" in out
    assert f"Workspace: {agent.workspace}" in out


def test_current_reports_plan_mode(capsys) -> None:
    agent = FakeAgent()
    agent._plan = True
    _run(["current"], agent)
    assert "Mode:      plan" in capsys.readouterr().out


# ── list ─────────────────────────────────────────────────────────────────


def test_list_reports_no_sessions_when_store_is_empty(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "agent_core.commands.session_cmd.list_sessions", lambda: []
    )
    _run(["list"], FakeAgent())
    assert "No sessions." in capsys.readouterr().out


def test_list_marks_locked_session_with_pid(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr(
        "agent_core.commands.session_cmd.probe_owner",
        lambda paths: {"pid": 4242} if paths.session_id == "work" else None,
    )
    _run(["list"], FakeAgent())
    out = capsys.readouterr().out
    assert "locked pid=4242" in out


# ── info ─────────────────────────────────────────────────────────────────


def test_info_without_args_prints_usage(capsys) -> None:
    _run(["info"], FakeAgent())
    assert "Usage: session info <id>" in capsys.readouterr().out


def test_info_prints_details_for_existing_session(capsys) -> None:
    create_session("work", workspace="C:/ws", model="m2", provider="prov")
    _run(["info", "work"], FakeAgent())
    out = capsys.readouterr().out
    assert "Session:   work" in out
    assert "Workspace: C:/ws" in out
    assert "Model:     m2" in out
    assert "Provider:  prov" in out
    assert "Locked:    no" in out


def test_info_falls_back_to_dashes_for_empty_fields(capsys) -> None:
    create_session("work")
    _run(["info", "work"], FakeAgent())
    out = capsys.readouterr().out
    assert "Workspace: -" in out
    assert "Model:     -" in out
    assert "Provider:  -" in out


def test_info_reports_missing_session(capsys) -> None:
    _run(["info", "ghost"], FakeAgent())
    assert "does not exist" in capsys.readouterr().out


def test_info_shows_lock_pid_when_locked(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr(
        "agent_core.commands.session_cmd.probe_owner",
        lambda paths: {"pid": 777},
    )
    _run(["info", "work"], FakeAgent())
    assert "Locked:    pid 777" in capsys.readouterr().out


# ── peers ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alias", ["peers", "who"])
def test_peers_reports_none(alias, capsys) -> None:
    _run([alias], FakeAgent())
    assert "No other live sessions" in capsys.readouterr().out


def test_peers_lists_live_sessions(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "agent_core.session.context.peers",
        lambda **kwargs: [
            {"session": "other", "pid": 99, "workspace": "C:/ws"}
        ],
    )
    _run(["peers"], FakeAgent())
    out = capsys.readouterr().out
    assert "other: pid 99 on C:/ws" in out


# ── new ──────────────────────────────────────────────────────────────────


def test_new_without_args_prints_usage(capsys) -> None:
    _run(["new"], FakeAgent())
    assert "Usage: session new <id>" in capsys.readouterr().out


def test_new_reports_duplicate_session(capsys) -> None:
    create_session("work")
    agent = FakeAgent()
    _run(["new", "work"], agent)
    out = capsys.readouterr().out
    assert "already exists" in out
    assert agent.switched_to is None


def test_new_uses_provider_hook_when_present(capsys) -> None:
    class ProviderAgent(FakeAgent):
        def _session_provider_name(self) -> str:
            return "lmstudio"

    agent = ProviderAgent()
    _run(["new", "work"], agent)
    assert agent.switched_to == "work"
    assert "Created and switched" in capsys.readouterr().out


# ── use ──────────────────────────────────────────────────────────────────


def test_use_without_args_prints_usage(capsys) -> None:
    _run(["use"], FakeAgent())
    assert "Usage: session use <id>" in capsys.readouterr().out


def test_use_keeps_default_session_id(capsys) -> None:
    agent = FakeAgent()
    _run(["use", "default"], agent)
    assert agent.switched_to == "default"
    assert "Switched to session 'default'." in capsys.readouterr().out


def test_use_reports_lock_error(capsys) -> None:
    class LockedAgent(FakeAgent):
        def switch_session(self, session_id: str) -> None:
            raise SessionLocked(session_id, {"pid": 5})

    agent = LockedAgent()
    _run(["use", "work"], agent)
    out = capsys.readouterr().out
    assert "already in use by another Agent1 process" in out
    assert agent.switched_to is None


# ── rename ───────────────────────────────────────────────────────────────


def test_rename_without_two_args_prints_usage(capsys) -> None:
    _run(["rename", "work"], FakeAgent())
    assert "Usage: session rename <old> <new>" in capsys.readouterr().out


def test_rename_refuses_active_session(capsys) -> None:
    create_session("work")
    agent = FakeAgent()
    agent.session_id = "work"
    _run(["rename", "work", "done"], agent)
    assert (
        "Switch to another session before renaming the active one."
        in capsys.readouterr().out
    )


def test_rename_refuses_locked_session(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr(
        "agent_core.commands.session_cmd.probe_owner",
        lambda paths: {"pid": 1234},
    )
    _run(["rename", "work", "done"], FakeAgent())
    assert "Session 'work' is locked by pid 1234." in capsys.readouterr().out


def test_rename_reports_missing_session(capsys) -> None:
    _run(["rename", "ghost", "done"], FakeAgent())
    assert "does not exist" in capsys.readouterr().out


def test_rename_renames_session(capsys) -> None:
    create_session("work")
    _run(["rename", "work", "Done Item"], FakeAgent())
    out = capsys.readouterr().out
    assert "Renamed session 'work' -> 'done-item'." in out
    assert [m.id for m in list_sessions() if m.id == "done-item"]


def test_rename_of_default_session_is_rejected(capsys) -> None:
    create_session("work")
    agent = FakeAgent()
    agent.session_id = "work"
    _run(["rename", "default", "other"], agent)
    assert "cannot be renamed" in capsys.readouterr().out


def test_rename_rejects_existing_target(capsys) -> None:
    create_session("work")
    create_session("done")
    _run(["rename", "work", "done"], FakeAgent())
    assert "already exists" in capsys.readouterr().out


# ── delete ───────────────────────────────────────────────────────────────


def test_delete_without_args_prints_usage(capsys) -> None:
    _run(["delete"], FakeAgent())
    assert "Usage: session delete <id>" in capsys.readouterr().out


def test_delete_refuses_locked_session(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr(
        "agent_core.commands.session_cmd.probe_owner",
        lambda paths: {"pid": 4321},
    )
    _run(["delete", "work"], FakeAgent())
    assert "Session 'work' is locked by pid 4321." in capsys.readouterr().out


def test_delete_is_cancelled_on_no(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    _run(["delete", "work"], FakeAgent())
    assert "Cancelled." in capsys.readouterr().out
    assert [m.id for m in list_sessions() if m.id == "work"]


def test_delete_reports_missing_session(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    _run(["delete", "ghost"], FakeAgent())
    assert "does not exist" in capsys.readouterr().out


def test_delete_removes_session_after_confirmation(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    _run(["delete", "work"], FakeAgent())
    assert "Deleted session 'work'." in capsys.readouterr().out
    assert not [m.id for m in list_sessions() if m.id == "work"]


def test_delete_default_session_is_rejected(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_session("work")
    agent = FakeAgent()
    agent.session_id = "work"
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    _run(["delete", "default"], agent)
    assert "cannot be deleted" in capsys.readouterr().out


# ── real lock path (no probe_owner monkeypatch) ───────────────────────────


def test_real_lock_blocks_rename(capsys) -> None:
    create_session("work")
    lock = SessionLock(paths_for("work"), workspace="C:/ws")
    lock.acquire()
    try:
        _run(["rename", "work", "done"], FakeAgent())
        out = capsys.readouterr().out
        assert "is locked by pid" in out
        assert [m.id for m in list_sessions() if m.id == "work"]
    finally:
        lock.release()


def test_real_lock_is_listed_as_locked(capsys) -> None:
    create_session("work")
    lock = SessionLock(paths_for("work"), workspace="C:/ws")
    lock.acquire()
    try:
        _run(["list"], FakeAgent())
        assert "locked pid=" in capsys.readouterr().out
    finally:
        lock.release()
