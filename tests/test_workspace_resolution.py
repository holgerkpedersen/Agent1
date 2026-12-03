"""Regression tests for workspace resolution and its system-prompt block.

Before :mod:`agent_core.workspace` existed the answer to "which directory is
the agent working on?" was derived from the *code*: ``AgentCore.DEFAULT_
WORKSPACE = dirname(dirname(abspath(__file__)))`` — Agent1's own checkout.  So
starting the agent inside another repository silently aimed every tool at
Agent1, and three layers disagreed about the root:

* ``AgentCore.DEFAULT_WORKSPACE`` (what the REPL used),
* ``AgentConfig.workspace_root`` (``AGENT_WORKSPACE_ROOT`` or cwd, never read),
* ``session.store.repo_root()`` (what startup pinned).

These tests pin the single precedence chain (explicit -> env -> project cwd ->
repo root) and the block that finally TELLS the model where it works.
"""

from __future__ import annotations

import os

import pytest

from agent_core import workspace as ws_mod
from agent_core.run_utils import (
    WORKSPACE_MARKER,
    strip_dynamic_system_blocks,
)
from agent_core.workspace import (
    WORKSPACE_ENV,
    looks_like_repo,
    resolve_workspace,
)


@pytest.fixture()
def proj(tmp_path):
    """A directory that looks like a project root."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    return root


@pytest.fixture()
def plain(tmp_path):
    """A directory WITHOUT any project marker."""
    root = tmp_path / "plain"
    root.mkdir()
    return root


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


# ── looks_like_repo ─────────────────────────────────────────────────────────


def test_looks_like_repo_true_for_marker(proj) -> None:
    assert looks_like_repo(proj) is True


def test_looks_like_repo_false_without_marker(plain) -> None:
    assert looks_like_repo(plain) is False


def test_looks_like_repo_false_for_missing_path(tmp_path) -> None:
    assert looks_like_repo(tmp_path / "nope") is False


def test_looks_like_repo_never_raises_on_garbage() -> None:
    assert looks_like_repo(None) is False  # type: ignore[arg-type]


def test_looks_like_repo_git_dir_counts(tmp_path) -> None:
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    assert looks_like_repo(root) is True


# ── resolve_workspace precedence ────────────────────────────────────────────


def test_explicit_path_wins_over_env_and_cwd(proj, plain, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    got = resolve_workspace(str(other), env={WORKSPACE_ENV: str(proj)}, cwd=str(plain))
    assert _norm(got) == _norm(other)


def test_env_wins_over_project_cwd(proj, plain) -> None:
    got = resolve_workspace(None, env={WORKSPACE_ENV: str(proj)}, cwd=str(plain))
    assert _norm(got) == _norm(proj)


def test_project_cwd_wins_over_repo_root(proj) -> None:
    got = resolve_workspace(None, env={}, cwd=str(proj))
    assert _norm(got) == _norm(proj)


def test_plain_cwd_falls_back_to_repo_root(plain) -> None:
    got = resolve_workspace(None, env={}, cwd=str(plain))
    assert _norm(got) == _norm(ws_mod._repo_root())
    # A stray directory (e.g. C:\Windows) must never become the workspace.
    assert _norm(got) != _norm(plain)


def test_bad_explicit_falls_through_to_env(proj, tmp_path) -> None:
    missing = tmp_path / "does-not-exist"
    got = resolve_workspace(
        str(missing), env={WORKSPACE_ENV: str(proj)}, cwd=str(tmp_path)
    )
    assert _norm(got) == _norm(proj)


def test_bad_env_falls_through_to_project_cwd(proj, tmp_path) -> None:
    got = resolve_workspace(
        None, env={WORKSPACE_ENV: str(tmp_path / "gone")}, cwd=str(proj)
    )
    assert _norm(got) == _norm(proj)


def test_empty_and_whitespace_are_ignored(proj) -> None:
    got = resolve_workspace("   ", env={WORKSPACE_ENV: "  "}, cwd=str(proj))
    assert _norm(got) == _norm(proj)


def test_always_returns_absolute_existing_dir(tmp_path) -> None:
    got = resolve_workspace(None, env={}, cwd=str(tmp_path))
    assert os.path.isabs(got)
    assert os.path.isdir(got)


def test_relative_explicit_is_absolutised(proj, tmp_path, monkeypatch) -> None:
    # A relative override is resolved against the PROCESS cwd (``_normalise``
    # uses ``os.path.abspath``), not against the *cwd* argument.  So move the
    # process onto the fixture's drive first: on CI ``tmp_path`` (C:) and the
    # checkout (D:) are on different mounts, where ``os.path.relpath`` raises
    # ``ValueError: path is on mount 'C:', start on mount 'D:'`` before
    # ``resolve_workspace`` is ever called.
    monkeypatch.chdir(tmp_path)
    rel = os.path.relpath(str(proj), os.getcwd())
    assert rel == "proj"  # genuinely relative, not an absolute path in disguise
    got = resolve_workspace(rel, env={}, cwd=str(tmp_path))
    assert os.path.isabs(got)
    assert _norm(got) == _norm(proj)


# ── AgentCore wiring ────────────────────────────────────────────────────────


def test_agent_uses_explicit_workspace(proj) -> None:
    import agent

    a = agent.Agent(workspace=str(proj))
    assert _norm(a.workspace) == _norm(proj)


def test_agent_workspace_is_not_the_code_checkout_when_given_another(proj) -> None:
    import agent

    a = agent.Agent(workspace=str(proj))
    assert _norm(a.workspace) != _norm(agent.AgentCore.DEFAULT_WORKSPACE)


def test_agent_env_override(proj, monkeypatch) -> None:
    import agent

    monkeypatch.setenv(WORKSPACE_ENV, str(proj))
    a = agent.Agent()
    assert _norm(a.workspace) == _norm(proj)


# ── the model-facing WORKSPACE block ────────────────────────────────────────


def test_block_names_the_absolute_root(proj) -> None:
    import agent

    a = agent.Agent(workspace=str(proj))
    block = a._workspace_block()
    assert block.startswith(WORKSPACE_MARKER)
    assert _norm(proj) in block.lower()
    # The model must be told how to switch, not only where it is.
    assert "workspace reset" in block


def test_block_empty_for_default_workspace() -> None:
    """A single-repo setup keeps a byte-identical prompt."""
    import agent

    a = agent.Agent(workspace=agent.AgentCore.DEFAULT_WORKSPACE)
    assert a._workspace_block() == ""


def test_block_reports_git_branch(proj) -> None:
    import agent

    (proj / ".git").mkdir()
    (proj / ".git" / "HEAD").write_text(
        "ref: refs/heads/feature-x\n", encoding="utf-8"
    )
    a = agent.Agent(workspace=str(proj))
    assert "feature-x" in a._workspace_block()


def test_block_marks_detached_head(proj) -> None:
    import agent

    (proj / ".git").mkdir()
    (proj / ".git" / "HEAD").write_text("a" * 40 + "\n", encoding="utf-8")
    a = agent.Agent(workspace=str(proj))
    assert "detached" in a._workspace_block()


def test_block_handles_non_git_root(plain) -> None:
    import agent

    a = agent.Agent(workspace=str(plain))
    assert "not a git working tree" in a._workspace_block()


def test_stripper_removes_workspace_block() -> None:
    """Rebuilding must replace the block, never accumulate copies."""
    prompt = "BASE PROMPT" + WORKSPACE_MARKER + "\nAbsolute working root: X\n"
    assert strip_dynamic_system_blocks(prompt) == "BASE PROMPT"


def test_rebuild_keeps_exactly_one_workspace_block(proj) -> None:
    import agent

    a = agent.Agent(workspace=str(proj))
    a._refresh_system_message("hello")
    a._refresh_system_message("hello again")
    content = a._chat_history[0]["content"]
    assert content.count(WORKSPACE_MARKER) == 1
    assert _norm(proj) in content.lower()


# ── the operator's setting must actually win ────────────────────────────────
#
# Report: "set the workspace to <path>" did nothing — the REPL kept reporting
# Agent1's own checkout.  Two independent reasons, both pinned below:
#
# 1. ``main()`` handed ``Agent.DEFAULT_WORKSPACE`` to session startup, and an
#    *explicit* value outranks every other source in ``resolve_workspace``.  The
#    historical default therefore shadowed the setting it was standing in for.
# 2. Nothing bridges ``.env`` into ``os.environ``, so a root written only to
#    ``.env`` — the documented place — was invisible to the resolver.


def test_resolve_workspace_reads_dotenv_when_env_is_unset(
    proj, tmp_path, monkeypatch
) -> None:
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    (launcher / ".env").write_text(
        f"{WORKSPACE_ENV}={proj}\n", encoding="utf-8"
    )
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    got = resolve_workspace(None, cwd=str(launcher))
    assert _norm(got) == _norm(proj)


def test_dotenv_root_is_found_by_walking_up_from_cwd(
    proj, tmp_path, monkeypatch
) -> None:
    env_root = tmp_path / "suite"
    nested = env_root / "a" / "b"
    nested.mkdir(parents=True)
    (env_root / ".env").write_text(f"{WORKSPACE_ENV}={proj}\n", encoding="utf-8")
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    assert _norm(resolve_workspace(None, cwd=str(nested))) == _norm(proj)


def test_dotenv_root_with_quotes_and_comments_is_parsed(
    proj, tmp_path, monkeypatch
) -> None:
    launcher = tmp_path / "quoted"
    launcher.mkdir()
    (launcher / ".env").write_text(
        f"# a comment\n{WORKSPACE_ENV}=\"{proj}\"\n", encoding="utf-8"
    )
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    assert _norm(resolve_workspace(None, cwd=str(launcher))) == _norm(proj)


def test_bad_dotenv_root_is_ignored_not_used(tmp_path, monkeypatch) -> None:
    launcher = tmp_path / "bad"
    launcher.mkdir()
    (launcher / ".env").write_text(
        f"{WORKSPACE_ENV}={tmp_path / 'gone'}\n", encoding="utf-8"
    )
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    got = resolve_workspace(None, cwd=str(launcher))
    assert os.path.isdir(got)
    assert _norm(got) != _norm(tmp_path / "gone")


def test_checkout_dotenv_is_used_when_launched_from_elsewhere(
    proj, tmp_path, monkeypatch
) -> None:
    """A launch outside the checkout must still honour the checkout's ``.env``.

    The double-click case: cwd is somewhere unrelated (``C:\\Users\\<me>``), so
    an upward walk from cwd finds nothing and the resolver silently fell back to
    the checkout root — the documented setting read as dead for exactly the
    launch mode it exists for.

    ``_repo_root`` is redirected at a tmp dir so no real ``.env`` is touched.
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text(f"{WORKSPACE_ENV}={proj}\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    monkeypatch.setattr(ws_mod, "_repo_root", lambda: str(checkout))
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)

    assert _norm(resolve_workspace(None, cwd=str(elsewhere))) == _norm(proj)


def test_unrelated_dotenv_does_not_hijack_via_checkout_fallback(
    proj, tmp_path, monkeypatch
) -> None:
    """The fallback reads the checkout's ``.env`` ONLY — never a stray ancestor.

    A ``.env`` in the directory the agent was launched from must win, so the
    fallback cannot leak a workspace in from somewhere further up.
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text(
        f"{WORKSPACE_ENV}={tmp_path / 'checkout-root'}\n", encoding="utf-8"
    )
    stale = tmp_path / "checkout-root"
    stale.mkdir()
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    (launcher / ".env").write_text(f"{WORKSPACE_ENV}={proj}\n", encoding="utf-8")

    monkeypatch.setattr(ws_mod, "_repo_root", lambda: str(checkout))
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)

    assert _norm(resolve_workspace(None, cwd=str(launcher))) == _norm(proj)


def test_configured_workspace_is_empty_without_a_setting(tmp_path, monkeypatch) -> None:
    # Hermetic: ``_repo_root`` is redirected at a tmp dir because the checkout's
    # own ``.env`` is now a real fallback source.  Without this stub the test
    # only passes on a machine with no configured root — it was passing by
    # accident, not by asserting the rule.
    monkeypatch.setattr(ws_mod, "_repo_root", lambda: str(tmp_path / "checkout"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    assert ws_mod.configured_workspace() == ""


def test_configured_workspace_ignores_missing_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path / "gone"))
    assert ws_mod.configured_workspace() == ""


def test_startup_workspace_yields_the_default_to_a_configured_root(
    proj, tmp_path, monkeypatch
) -> None:
    """The bug: forwarding the default made the configured root unreachable."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(WORKSPACE_ENV, str(proj))
    assert ws_mod.startup_workspace(ws_mod.historical_default_workspace()) is None


def test_startup_workspace_still_forwards_a_real_flag(proj, plain, monkeypatch) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(proj))
    assert ws_mod.startup_workspace(str(plain)) == str(plain)


def test_startup_workspace_forwards_default_when_nothing_is_configured(
    tmp_path, monkeypatch
) -> None:
    """The launcher contract: started outside a checkout, still use the checkout."""
    # Hermetic for the same reason as above: the checkout's own ``.env`` is a
    # real fallback source, so "nothing is configured" must be pinned, not
    # assumed.
    monkeypatch.setattr(ws_mod, "_repo_root", lambda: str(tmp_path / "checkout"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)
    default = ws_mod.historical_default_workspace()
    assert ws_mod.startup_workspace(default) == default


def test_startup_workspace_returns_none_for_no_hint_when_configured(
    proj, monkeypatch
) -> None:
    monkeypatch.setenv(WORKSPACE_ENV, str(proj))
    assert ws_mod.startup_workspace(None) is None
