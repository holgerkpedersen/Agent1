"""Tests for :mod:`agent_core.workspace_identity`.

The point of the module is that a workspace can be *named* in a prompt
("Kanban") and tied to a *physical* root (``C:\\Dev\\Kanban``).  Every test
below pins one of the guarantees that makes that safe:

* names resolve to absolute, existing directories;
* comparison is canonical, so ``C:\\Dev\\Agent1`` and ``c:/dev/agent1/`` agree;
* the current workspace is never reported as a foreign mention, so the ordinary
  prompt stays byte-identical;
* a corrupt or missing alias file degrades to the built-ins instead of raising.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_core import workspace_identity as wi


@pytest.fixture
def roots(tmp_path: Path):
    """Two sibling checkouts standing in for ``C:\\Dev\\Agent1``/``Kanban``."""
    agent = tmp_path / "Agent1"
    kanban = tmp_path / "Kanban"
    agent.mkdir()
    kanban.mkdir()
    return agent, kanban


@pytest.fixture
def no_ambient_aliases(monkeypatch):
    """Cut the process environment and user file out of the picture."""
    monkeypatch.delenv(wi.WORKSPACE_ALIAS_ENV, raising=False)
    monkeypatch.setattr(wi, "load_user_aliases", lambda path=None: {})


# ── canonical comparison ────────────────────────────────────────────────────


def test_canonical_folds_case_separators_and_trailing_slash(tmp_path: Path) -> None:
    """The three spellings a human/git/dir produce must compare equal."""
    a = wi.canonical(tmp_path)
    b = wi.canonical(str(tmp_path).replace("\\", "/"))
    c = wi.canonical(str(tmp_path) + os.sep)
    assert a == b == c


def test_canonical_of_empty_is_empty() -> None:
    assert wi.canonical(None) == ""
    assert wi.canonical("") == ""


def test_canonical_folds_case_on_every_host(tmp_path: Path) -> None:
    """Regression (CI): ``normcase`` is a no-op on POSIX.

    The comparison form must fold case regardless of host, or naming a
    workspace in a different case finds nothing on Linux while it works on
    Windows.
    """
    assert wi.canonical(tmp_path) == wi.canonical(str(tmp_path).upper())


# ── the alias table ─────────────────────────────────────────────────────────


def test_table_merges_builtin_env_and_user(roots, monkeypatch) -> None:
    agent, kanban = roots
    env = {wi.WORKSPACE_ALIAS_ENV: f"kanban={kanban}"}
    table = wi.alias_table(env=env, user_aliases={"agent1": str(agent)})
    # env overrides the built-in Kanban path, user file overrides Agent1.
    assert table["kanban"] == wi._abs(kanban)
    assert table["agent1"] == wi._abs(agent)
    assert table["agent"] == wi._abs(agent)


def test_env_aliases_accept_semicolon_and_comma(roots) -> None:
    agent, kanban = roots
    raw = f"kanban={kanban};agent1={agent}"
    parsed = wi._parse_env_aliases(raw)
    assert parsed["kanban"] == str(kanban)
    assert parsed["agent1"] == str(agent)
    parsed_comma = wi._parse_env_aliases(f"kanban={kanban},agent1={agent}")
    assert set(parsed_comma) == {"kanban", "agent1"}


def test_env_aliases_skip_malformed_pairs(roots) -> None:
    _, kanban = roots
    parsed = wi._parse_env_aliases(f"nonsense;kanban={kanban};=empty")
    assert parsed == {"kanban": str(kanban)}


def test_alias_names_are_case_and_separator_insensitive() -> None:
    assert wi.normalize_alias("  KanBan ") == "kanban"
    assert wi.normalize_alias("my\\repo") == "my-repo"


# ── naming the root in force ────────────────────────────────────────────────


def test_workspace_name_finds_the_alias_for_a_root(roots) -> None:
    agent, kanban = roots
    aliases = {"kanban": str(kanban), "agent1": str(agent)}
    assert wi.workspace_name(kanban, env={}, user_aliases=aliases) == "kanban"
    assert wi.workspace_name(agent, env={}, user_aliases=aliases) == "agent1"


def test_workspace_name_ignores_trailing_separator_and_case(roots) -> None:
    _, kanban = roots
    aliases = {"kanban": str(kanban)}
    for spelling in (kanban, str(kanban) + os.sep, str(kanban).upper()):
        assert wi.workspace_name(spelling, env={}, user_aliases=aliases) == "kanban"


def test_workspace_name_is_empty_for_an_unregistered_root(tmp_path: Path) -> None:
    other = tmp_path / "Elsewhere"
    other.mkdir()
    assert wi.workspace_name(other, env={}, user_aliases={}) == ""


def test_describe_identity_attaches_the_name(roots) -> None:
    _, kanban = roots
    ident = wi.describe_identity(kanban, env={}, user_aliases={"kanban": str(kanban)})
    assert ident.name == "kanban"
    assert ident.label == "kanban"
    assert wi.canonical(ident.path) == wi.canonical(kanban)


def test_label_falls_back_to_the_directory_name(tmp_path: Path) -> None:
    other = tmp_path / "Solo"
    other.mkdir()
    ident = wi.describe_identity(other, env={}, user_aliases={})
    assert ident.name == ""
    assert ident.label == "Solo"


# ── mentions in a prompt ────────────────────────────────────────────────────


def test_mention_returns_the_physical_root(roots) -> None:
    """The whole point: the word "Kanban" becomes C:\\Dev\\Kanban."""
    agent, kanban = roots
    aliases = {"kanban": str(kanban), "agent1": str(agent)}
    found = wi.mentioned_workspaces(
        "can you help to handle kanban list of cards?",
        current=agent,
        env={},
        user_aliases=aliases,
    )
    assert [f.name for f in found] == ["kanban"]
    assert wi.canonical(found[0].path) == wi.canonical(kanban)


def test_mention_of_the_current_workspace_is_not_foreign(roots) -> None:
    """Talking about the repo we are already in must stay silent."""
    agent, kanban = roots
    aliases = {"kanban": str(kanban), "agent1": str(agent)}
    assert (
        wi.mentioned_workspaces(
            "fix the Agent1 tests", current=agent, env={}, user_aliases=aliases
        )
        == []
    )
    assert (
        wi.mention_advice(
            "fix the Agent1 tests", agent, env={}, user_aliases=aliases
        )
        == ""
    )


def test_mention_needs_a_whole_word(roots) -> None:
    agent, kanban = roots
    aliases = {"agent": str(agent), "kanban": str(kanban)}
    found = wi.mentioned_workspaces(
        "agent10 is unrelated", current=kanban, env={}, user_aliases=aliases
    )
    assert found == []


def test_mention_ignores_aliases_with_no_directory(roots, tmp_path: Path) -> None:
    """A built-in entry for a checkout this machine lacks must be inert."""
    agent, _ = roots
    ghost = tmp_path / "DoesNotExist"
    found = wi.mentioned_workspaces(
        "look at kanban", current=agent, env={}, user_aliases={"kanban": str(ghost)}
    )
    assert found == []


def test_advice_names_both_the_mention_and_the_current_root(roots) -> None:
    agent, kanban = roots
    aliases = {"kanban": str(kanban), "agent1": str(agent)}
    advice = wi.mention_advice(
        "work on the kanban cards", agent, env={}, user_aliases=aliases
    )
    assert "kanban" in advice.lower()
    assert wi._abs(kanban).lower() in advice.lower()
    assert "agent1" in advice.lower()
    # It must point at the escape hatch, not just complain.
    assert "workspace <path>" in advice


def test_advice_is_empty_without_a_mention(roots) -> None:
    agent, kanban = roots
    aliases = {"kanban": str(kanban), "agent1": str(agent)}
    advice = wi.mention_advice(
        "just fix the bug", agent, env={}, user_aliases=aliases
    )
    assert advice == ""


# ── persistence and failure behaviour ───────────────────────────────────────


def test_register_then_resolve_round_trip(roots, tmp_path, monkeypatch) -> None:
    _, kanban = roots
    target = tmp_path / "aliases.json"
    monkeypatch.setenv(wi.ALIAS_FILE_ENV, str(target))
    stored = wi.register_alias("Kanban", kanban)
    assert wi.canonical(stored) == wi.canonical(kanban)
    assert wi.resolve_alias("kanban", env={}) == wi._abs(kanban)
    assert json.loads(target.read_text(encoding="utf-8"))["aliases"]["kanban"]


def test_register_rejects_a_non_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(wi.ALIAS_FILE_ENV, str(tmp_path / "a.json"))
    with pytest.raises(wi.WorkspaceIdentityError):
        wi.register_alias("ghost", tmp_path / "missing")


def test_register_rejects_an_empty_name(roots, tmp_path, monkeypatch) -> None:
    _, kanban = roots
    monkeypatch.setenv(wi.ALIAS_FILE_ENV, str(tmp_path / "a.json"))
    with pytest.raises(wi.WorkspaceIdentityError):
        wi.register_alias("   ", kanban)


def test_unregister_removes_only_that_name(roots, tmp_path, monkeypatch) -> None:
    agent, kanban = roots
    monkeypatch.setenv(wi.ALIAS_FILE_ENV, str(tmp_path / "a.json"))
    wi.register_alias("kanban", kanban)
    wi.register_alias("agent1", agent)
    assert wi.unregister_alias("kanban") is True
    assert wi.unregister_alias("kanban") is False
    assert wi.resolve_alias("agent1", env={}) == wi._abs(agent)


def test_corrupt_alias_file_degrades_to_builtins(tmp_path, monkeypatch) -> None:
    """A broken file must not break a chat turn."""
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    monkeypatch.delenv(wi.WORKSPACE_ALIAS_ENV, raising=False)
    assert wi.load_user_aliases(broken) == {}
    table = wi.alias_table(env={}, user_aliases=wi.load_user_aliases(broken))
    assert "kanban" in table


def test_user_file_accepts_flat_and_wrapped_shapes(tmp_path, monkeypatch) -> None:
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps({"kanban": r"C:\Dev\Kanban"}), encoding="utf-8")
    assert wi.load_user_aliases(flat)["kanban"] == r"C:\Dev\Kanban"
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"aliases": {"kanban": r"C:\Dev\Kanban"}}), encoding="utf-8"
    )
    assert wi.load_user_aliases(wrapped)["kanban"] == r"C:\Dev\Kanban"


def test_missing_alias_file_is_not_an_error(tmp_path: Path) -> None:
    assert wi.load_user_aliases(tmp_path / "nope.json") == {}
