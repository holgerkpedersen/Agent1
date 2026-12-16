"""Regression tests for strict-mode workspace grants (Kanban card 879f7d80).

Strict mode gated the ``run`` tool on *binaries* only, so
``python -m pytest C:\\Dev\\Kanban\\tests`` — an allow-listed program pointed at
another repository — ran unchallenged, and there was no sanctioned way to do
it deliberately either.  The fix has three parts, each covered here:

1. a session-scoped grant store (:mod:`agent_core.workspace_grant`),
2. a command scan that finds the cross-workspace token,
3. a refusal that names the exact ``workspace grant`` command — plus a prompt
   block listing the grants already in force, so the model does not ask twice
   for access the user has given.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

import pytest

from agent_core import workspace_grant as wg
from agent_core.commands.workspace_cmd import WorkspaceCommand


@pytest.fixture()
def agent(tmp_path):
    import agent as agent_module

    root = tmp_path / "home"
    root.mkdir()
    return agent_module.Agent(workspace=str(root))


@pytest.fixture()
def grant_file(agent):
    """Point the active session's state dir at tmp_path and return the file."""
    from agent_core.session import context as session_context
    from agent_core.session.models import SessionPaths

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
        path = wg.grant_file_for(agent)
        assert path
        yield path
    finally:
        session_context._ACTIVE_PATHS = previous


@pytest.fixture()
def other_repo(tmp_path):
    path = tmp_path / "kanban"
    path.mkdir()
    (path / "pyproject.toml").write_text("[project]\nname='k'\n", encoding="utf-8")
    return str(path)


@pytest.fixture()
def no_temp_exemption(monkeypatch):
    """Drop the temp-dir carve-out so fixtures under tmp_path are not exempt.

    ``default_exempt_paths`` deliberately exempts ``tempfile.gettempdir()``.
    Every fixture repo here lives under ``tmp_path`` — inside it — so without
    this the scan would be trivially satisfied and the tests would prove
    nothing about the rule itself.
    """
    monkeypatch.setattr(
        wg,
        "default_exempt_paths",
        lambda state_dir=None: [state_dir] if state_dir else [],
    )


def _run_cmd(args, agent) -> bool:
    return asyncio.run(WorkspaceCommand().execute(list(args), agent))


# ── containment helpers ─────────────────────────────────────────────────────


def test_is_under_does_not_let_a_sibling_prefix_through(tmp_path) -> None:
    base = str(tmp_path / "Agent1")
    sibling = str(tmp_path / "Agent1x")
    assert wg.is_under(base, base) is True
    assert wg.is_under(sibling, base) is False


def test_within_any_rejects_an_ancestor_of_the_grant(other_repo) -> None:
    inside = os.path.join(other_repo, "tests")
    assert wg.within_any(inside, [other_repo]) is True
    assert wg.within_any(os.path.dirname(other_repo), [other_repo]) is False


def test_covered_by_any_allows_the_parent_of_the_root(other_repo) -> None:
    """A listing of the parent directory is not a workspace switch."""
    assert wg.covered_by_any(os.path.dirname(other_repo), [other_repo]) is True


def test_same_directory_asks_the_filesystem_not_normcase(tmp_path) -> None:
    """The grant decision must not run on ``os.path.normcase``'s guess.

    ``normcase`` is a no-op on POSIX, so it cannot know that macOS HFS+/APFS
    fold case; there the strings differ and the directory is one and the same.
    A link has to be one directory on EVERY host, so this asserts identity the
    way the grant check now does.
    """
    target = tmp_path / "Run"
    target.mkdir()
    link = tmp_path / "alias"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this filesystem")
    assert wg.same_directory(str(target), str(link)) is True
    # The raw paths differ (one is a symlink name, one is the target), but
    # canonical() resolves symlinks via realpath(), so both canonical forms
    # converge.  That is fine: same_directory() uses os.path.samefile() for
    # identity, not string comparison.  What matters is that the two paths
    # are NOT equal as strings before canonicalization — proving that a
    # naive string check would have said "different directory".
    assert str(target) != str(link)
    # …and it is still a containment decision: the alias stays inside its own
    # parent, not inside the target's parent's sibling.
    assert wg.is_granted(str(target), None) is False
    assert wg.within_any(str(link), [str(target)]) is True


def test_is_under_trusts_file_identity_over_the_path_spelling(
    tmp_path, monkeypatch
) -> None:
    """The containment check must CONSULT the filesystem, not only the strings.

    ``canonical()`` spells these two roots apart; a filesystem that identifies
    them as one directory (case-folding mount, junction, bind mount) is the
    truth the sandbox has to follow, or a grant covers a path the OS says is
    something else.  The identity answer is stubbed so the wiring is checked on
    every host, including the ones where creating such a link needs privileges.
    """
    left = tmp_path / "Run"
    right = tmp_path / "Other"
    left.mkdir()
    right.mkdir()
    assert wg.canonical(str(left)) != wg.canonical(str(right))
    assert wg.is_under(str(left), str(right)) is False
    monkeypatch.setattr(wg.os.path, "samefile", lambda a, b: True)
    assert wg.is_under(str(left), str(right)) is True
    assert wg.covered_by_any(str(left), [str(right)]) is True
    assert wg.within_any(str(left), [str(right)]) is True


def test_a_missing_path_falls_back_to_the_string_form(other_repo) -> None:
    """A grant target that does not exist yet still compares by spelling."""
    assert wg.same_directory(other_repo, other_repo + os.sep) is True
    assert wg.same_directory(other_repo, os.path.join(other_repo, "nope")) is False
    assert wg.same_directory("", other_repo) is False


# ── grant store ─────────────────────────────────────────────────────────────


def test_add_grant_is_idempotent_and_persisted(grant_file, other_repo) -> None:
    first = wg.add_grant(grant_file, other_repo)
    second = wg.add_grant(grant_file, other_repo)
    assert first == second
    stored = json.loads(Path(grant_file).read_text(encoding="utf-8"))
    assert stored["version"] == wg.GRANT_VERSION
    assert len(stored["grants"]) == 1
    assert wg.granted_paths(grant_file) == [first]


def test_add_grant_rejects_a_missing_directory(grant_file, tmp_path) -> None:
    with pytest.raises(ValueError):
        wg.add_grant(grant_file, str(tmp_path / "not-there"))
    assert wg.granted_paths(grant_file) == []


def test_corrupt_grant_file_fails_closed(grant_file) -> None:
    Path(grant_file).write_text("{not json", encoding="utf-8")
    assert wg.load_grants(grant_file) == []
    assert wg.granted_paths(grant_file) == []


def test_revoke_and_clear(grant_file, other_repo, tmp_path) -> None:
    second = tmp_path / "second"
    second.mkdir()
    wg.add_grant(grant_file, other_repo)
    wg.add_grant(grant_file, str(second))
    assert len(wg.granted_paths(grant_file)) == 2
    assert wg.remove_grant(grant_file, other_repo) is True
    assert wg.remove_grant(grant_file, other_repo) is False
    assert len(wg.granted_paths(grant_file)) == 1
    assert wg.clear_grants(grant_file) == 1
    assert wg.granted_paths(grant_file) == []


def test_is_granted_covers_children_only(grant_file, other_repo) -> None:
    wg.add_grant(grant_file, other_repo)
    assert wg.is_granted(other_repo, grant_file) is True
    assert wg.is_granted(os.path.join(other_repo, "tests"), grant_file) is True
    assert wg.is_granted(os.path.dirname(other_repo), grant_file) is False


# ── command scanning ────────────────────────────────────────────────────────


def test_scan_flags_a_cross_workspace_test_run(other_repo, tmp_path) -> None:
    own = tmp_path / "own"
    own.mkdir()
    cmd = f"python -m pytest {other_repo}\\tests"
    violation = wg.find_scope_violation(
        cmd, allowed_roots=[str(own)], base_dir=str(own)
    )
    assert violation is not None
    assert violation.token.startswith(other_repo)


def test_scan_allows_a_command_inside_the_root(other_repo) -> None:
    inside = os.path.join(other_repo, "tests")
    assert wg.find_scope_violation(f"python -m pytest {inside}", [other_repo]) is None


def test_scan_allows_a_granted_workspace(other_repo, tmp_path) -> None:
    own = tmp_path / "own"
    own.mkdir()
    cmd = f"python -m pytest {other_repo}\\tests"
    assert wg.find_scope_violation(cmd, [str(own)]) is not None
    assert wg.find_scope_violation(cmd, [str(own), other_repo]) is None


def test_scan_keeps_a_quoted_path_with_spaces_whole(tmp_path) -> None:
    spaced = tmp_path / "My Repo"
    spaced.mkdir()
    own = tmp_path / "own"
    own.mkdir()
    cmd = f'python -m pytest "{spaced}\\tests"'
    violation = wg.find_scope_violation(cmd, [str(own)])
    assert violation is not None
    # The whole quoted span is one token, not "...\My".
    assert "My Repo" in violation.token


def test_scan_catches_a_relative_escape(other_repo) -> None:
    violation = wg.find_scope_violation(
        "python -m pytest ..\\sibling\\tests", [other_repo], base_dir=other_repo
    )
    assert violation is not None
    assert violation.token.startswith("..")


def test_scan_ignores_flags_and_bare_words(other_repo) -> None:
    assert wg.find_scope_violation("git status --short -b", [other_repo]) is None
    assert wg.find_scope_violation("python -m pytest -q tests", [other_repo]) is None


# ── command switches vs. real paths (host-independent) ─────────────────────


def test_scan_ignores_windows_style_switches(other_repo) -> None:
    """Regression (CI): ``findstr /n x file.txt`` must not be a scope escape.

    On Windows ``os.path.isabs("/n")`` is True (it resolves to ``C:\\n``), so
    the scanner refused an ordinary command and the run tool never started it.
    The same command text reaches the scanner on a POSIX runner, where ``/n``
    looks like a real absolute path — so the test pins the SHAPE rule, which
    must behave identically on both hosts.
    """
    assert wg.find_scope_violation("findstr /n x file.txt", [other_repo]) is None
    assert (
        wg.find_scope_violation('findstr /c:"passed" file.txt', [other_repo]) is None
    )


def test_scan_ignores_a_switch_inside_a_pipeline(other_repo) -> None:
    """The piped form from the elapsed-budget test: ``... | findstr /c:"passed"``."""
    cmd = 'python -m pytest --lf -q --no-cov 2>&1 | findstr /c:"passed"'
    assert wg.find_scope_violation(cmd, [other_repo]) is None


def test_scan_still_flags_real_posix_locations(other_repo) -> None:
    """The switch exemption must not swallow genuine absolute paths."""
    for cmd in ("cat /etc/passwd", "python -m pytest /usr/bin/x"):
        assert wg.find_scope_violation(cmd, [other_repo]) is not None, cmd


def test_scan_treats_backslash_paths_as_one_location_on_posix(other_repo) -> None:
    """Regression (CI): a Windows-separated path inside the root is not an escape.

    ``os.path`` on Linux does not know ``\\`` is a separator, so
    ``{repo}\\tests`` canonicalised to ``/tmp/x/kanban\\tests`` and read as
    outside the allowed root — refusing exactly the path that was allowed.
    """
    cmd = f"python -m pytest {other_repo}\\tests"
    assert wg.find_scope_violation(cmd, [other_repo]) is None
    assert wg.find_scope_violation(cmd, [other_repo], base_dir=other_repo) is None


def test_scan_exempts_system_locations(other_repo) -> None:
    exempt = wg.default_exempt_paths(None)
    temp_dir = tempfile.gettempdir()
    assert temp_dir in exempt
    cmd = f'python -c "open(r\'{temp_dir}\\x.txt\')"'
    assert wg.find_scope_violation(cmd, [other_repo], exempt_paths=exempt) is None


# ── refusal text ────────────────────────────────────────────────────────────


def test_refusal_names_the_command_the_human_types(other_repo, grant_file) -> None:
    violation = wg.WorkspaceScopeViolation(
        f"{other_repo}\\tests", os.path.join(other_repo, "tests")
    )
    text = wg.refusal_message(violation, other_repo, grant_file)
    assert "not granted" in text
    assert "workspace grant" in text
    assert wg.grant_command(violation.resolved) in text


def test_refusal_lists_grants_already_in_force(
    other_repo, grant_file, tmp_path
) -> None:
    second = tmp_path / "second"
    second.mkdir()
    wg.add_grant(grant_file, str(second))
    violation = wg.WorkspaceScopeViolation("x", other_repo)
    text = wg.refusal_message(violation, other_repo, grant_file)
    assert "Granted this session:" in text
    assert str(second) in text


# ── REPL command ────────────────────────────────────────────────────────────


def test_repl_grant_writes_the_session_file(
    agent, grant_file, other_repo, capsys
) -> None:
    assert _run_cmd(["grant", other_repo], agent) is True
    # The store keeps the human-readable path; the CHECK folds case.
    stored = wg.granted_paths(grant_file)
    assert len(stored) == 1
    assert wg.canonical(stored[0]) == wg.canonical(other_repo)
    out = capsys.readouterr().out
    assert "granted for this session" in out


def test_repl_grant_without_a_path_reports_usage(agent, grant_file) -> None:
    assert _run_cmd(["grant"], agent) is True
    assert wg.granted_paths(grant_file) == []


def test_repl_grant_refuses_a_missing_directory(agent, grant_file, tmp_path) -> None:
    assert _run_cmd(["grant", str(tmp_path / "nope")], agent) is False
    assert wg.granted_paths(grant_file) == []


def test_repl_grants_lists_and_revoke_withdraws(
    agent, grant_file, other_repo, capsys
) -> None:
    _run_cmd(["grant", other_repo], agent)
    capsys.readouterr()
    assert _run_cmd(["grants"], agent) is True
    assert "granted for this session" in capsys.readouterr().out
    assert _run_cmd(["revoke", other_repo], agent) is True
    assert wg.granted_paths(grant_file) == []


def test_repl_grants_reports_an_empty_session(agent, grant_file, capsys) -> None:
    assert _run_cmd(["grants"], agent) is True
    assert "No workspace grants" in capsys.readouterr().out


# ── prompt block ────────────────────────────────────────────────────────────


def test_prompt_block_is_empty_without_grants(agent, grant_file) -> None:
    assert agent._workspace_grants_block() == ""


def test_prompt_block_lists_a_grant_and_forbids_re_asking(
    agent, grant_file, other_repo
) -> None:
    wg.add_grant(grant_file, other_repo)
    block = agent._workspace_grants_block()
    assert "WORKSPACE GRANTS" in block
    assert "granted this session" in block
    assert "Do NOT" in block


def test_prompt_block_is_rebuilt_not_appended(
    agent, grant_file, other_repo, tmp_path
) -> None:
    """A second grant must not leave two blocks in the system prompt."""
    from agent_core.run_utils import WORKSPACE_GRANTS_MARKER

    wg.add_grant(grant_file, other_repo)
    agent._chat_history = [{"role": "system", "content": "base"}]
    agent._refresh_system_message()
    first = agent._chat_history[0]["content"]
    assert first.count(WORKSPACE_GRANTS_MARKER) == 1
    second_repo = tmp_path / "secondrepo"
    second_repo.mkdir()
    wg.add_grant(grant_file, str(second_repo))
    agent._refresh_system_message()
    second = agent._chat_history[0]["content"]
    assert second.count(WORKSPACE_GRANTS_MARKER) == 1
    assert "secondrepo" in second
    assert len(second) > len(first)


def test_prompt_block_survives_a_broken_grant_file(agent, grant_file) -> None:
    Path(grant_file).write_text("{broken", encoding="utf-8")
    assert agent._workspace_grants_block() == ""


# ── run-tool enforcement ────────────────────────────────────────────────────


def test_run_tool_refuses_until_the_workspace_is_granted(
    agent, grant_file, other_repo, no_temp_exemption
) -> None:
    from agent_core.handlers.nlp_tools import _workspace_scope_refusal

    cmd = f"python -m pytest {other_repo}\\tests"
    refusal = _workspace_scope_refusal(agent, cmd)
    assert refusal is not None
    assert "workspace grant" in refusal
    wg.add_grant(grant_file, other_repo)
    assert _workspace_scope_refusal(agent, cmd) is None


def test_run_tool_allows_a_command_inside_the_root(agent, grant_file) -> None:
    from agent_core.handlers.nlp_tools import _workspace_scope_refusal

    assert _workspace_scope_refusal(agent, "python -m pytest tests/test_x.py") is None
