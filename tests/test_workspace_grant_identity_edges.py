"""Edge-case regression tests for workspace grants and workspace identity.

The bulk behaviour of :mod:`agent_core.workspace_grant` and
:mod:`agent_core.workspace_identity` is covered by ``test_workspace_grant.py``
and ``test_workspace_identity.py``.  This file pins the *defensive* branches
that only fire on damaged input or degenerate arguments, because those are
exactly the fail-closed paths a security guard must never regress on:

* a path the OS refuses to canonicalise (embedded NUL) must read as "no path",
  never as an absolute root that silently matches everything;
* an empty / non-string path must never be mistaken for a granted root;
* a grant file of the wrong shape (list instead of object, wrong ``version``,
  ``grants`` not a list) must fail CLOSED to "no grants";
* a command scan with no allowed roots returns no violation, and an exempt
  directory outside the roots stays quiet;
* ``summary_lines`` states how many grants it hid past *limit*;
* the alias table ignores an entry with an empty name or empty value, an
  unparsable alias file degrades to ``{}``, ``workspace_name("")`` is ``""``,
  a token-less message mentions nothing, and a write failure in
  ``register_alias`` surfaces as ``WorkspaceIdentityError``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_core import workspace_grant as wg
from agent_core import workspace_identity as wi


def _realpath_failing(predicate=lambda _path: True):
    """A stand-in for ``os.path.realpath`` that raises for matching paths."""
    real = os.path.realpath

    def fake(path, *args, **kwargs):
        if predicate(str(path)):
            raise OSError("cannot resolve path")
        return real(path, *args, **kwargs)

    return fake


# ── workspace_grant: path helpers ───────────────────────────────────────────


def test_canonical_degrades_to_empty_when_realpath_fails(monkeypatch) -> None:
    """An unresolvable path must read as "no path", never as a root."""
    monkeypatch.setattr(wg.os.path, "realpath", _realpath_failing())
    assert wg.canonical("some/path") == ""


def test_is_under_is_false_when_either_side_is_unusable(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert wg.is_under("", str(root)) is False
    assert wg.is_under(str(root), "") is False


def test_covered_by_any_is_false_for_an_unusable_path(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert wg.covered_by_any("", [str(root)]) is False


def test_covered_by_any_skips_roots_it_cannot_canonicalise(
    tmp_path: Path, monkeypatch
) -> None:
    """An empty root or one that will not canonicalise is skipped, not fatal."""
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(
        wg.os.path, "realpath", _realpath_failing(lambda p: "unusable" in p)
    )
    assert wg.covered_by_any(str(root), ["", str(tmp_path / "unusable")]) is False


# ── workspace_grant: grant store fails closed ──────────────────────────────


def test_load_grants_ignores_a_non_object_payload(tmp_path: Path) -> None:
    grant_file = tmp_path / "workspace_grants.json"
    grant_file.write_text("[1, 2, 3]", encoding="utf-8")
    assert wg.load_grants(str(grant_file)) == []


def test_load_grants_ignores_a_future_version(tmp_path: Path) -> None:
    grant_file = tmp_path / "workspace_grants.json"
    grant_file.write_text(
        json.dumps(
            {"version": wg.GRANT_VERSION + 1, "grants": [{"path": str(tmp_path)}]}
        ),
        encoding="utf-8",
    )
    assert wg.load_grants(str(grant_file)) == []


def test_load_grants_ignores_a_non_list_grants_field(tmp_path: Path) -> None:
    grant_file = tmp_path / "workspace_grants.json"
    grant_file.write_text(
        json.dumps({"version": wg.GRANT_VERSION, "grants": {"path": str(tmp_path)}}),
        encoding="utf-8",
    )
    assert wg.load_grants(str(grant_file)) == []


def test_grant_file_for_returns_empty_when_no_state_dir(monkeypatch) -> None:
    """Without a session state directory there is nowhere to store grants."""
    from agent_core.session import context as session_context

    def _boom():
        raise RuntimeError("no active session")

    monkeypatch.setattr(session_context, "current_paths", _boom)

    class _Agent:
        pass

    assert wg.grant_file_for(_Agent()) == ""


# ── workspace_grant: command scan edge cases ───────────────────────────────


def test_scan_with_no_allowed_roots_returns_no_violation(tmp_path: Path) -> None:
    assert wg.find_scope_violation(f"python {tmp_path / 'x.py'}", []) is None


def test_scan_skips_a_token_that_cannot_be_resolved(
    tmp_path: Path, monkeypatch
) -> None:
    """A token resolving to nothing is not a violation (it names no root)."""
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(
        wg.os.path, "realpath", _realpath_failing(lambda p: "unusable" in p)
    )
    assert (
        wg.find_scope_violation(f"python {tmp_path / 'unusable'}", [str(root)])
        is None
    )


def test_scan_exempts_a_location_outside_the_allowed_roots(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    exempt = tmp_path / "exempt"
    exempt.mkdir()
    command = f'python "{exempt / "script.py"}"'
    assert (
        wg.find_scope_violation(
            command, [str(root)], exempt_paths=[str(exempt)]
        )
        is None
    )


def test_summary_lines_reports_grants_hidden_past_the_limit(tmp_path: Path) -> None:
    grant_file = tmp_path / "workspace_grants.json"
    grants = [
        {"path": f"C:\\Dev\\Repo{i}", "granted_at": "2024-01-01T00:00:00+00:00"}
        for i in range(8)
    ]
    wg._save_grants(str(grant_file), grants)
    lines = wg.summary_lines(str(grant_file), limit=6)
    assert len(lines) == 1
    assert lines[0].startswith(wg.GRANTS_PROMPT_PREFIX)
    assert "(+2 more" in lines[0]


# ── workspace_identity: alias table and naming ─────────────────────────────


def test_identity_canonical_degrades_to_empty_when_realpath_fails(monkeypatch) -> None:
    """An unresolvable path must read as "no path", never as a match."""
    monkeypatch.setattr(wi.os.path, "realpath", _realpath_failing())
    assert wi.canonical("some/path") == ""


def test_alias_table_skips_an_entry_with_an_empty_name_or_value(tmp_path: Path) -> None:
    other = tmp_path / "Elsewhere"
    other.mkdir()
    table = wi.alias_table(
        env={},
        user_aliases={"   ": str(other), "ghost": "   "},
    )
    assert "ghost" not in table


def test_load_user_aliases_returns_empty_for_a_non_object_file(tmp_path: Path) -> None:
    alias_file = tmp_path / "workspaces.json"
    alias_file.write_text("[1, 2, 3]", encoding="utf-8")
    assert wi.load_user_aliases(str(alias_file)) == {}


def test_workspace_name_of_an_empty_path_is_empty() -> None:
    assert wi.workspace_name("", env={}, user_aliases={}) == ""


def test_mention_of_a_tokenless_message_mentions_nothing() -> None:
    assert wi.mentioned_workspaces("!!!", current=None, env={}, user_aliases={}) == []


def test_register_alias_write_failure_raises_identity_error(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "workspaces.json"
    monkeypatch.setenv(wi.ALIAS_FILE_ENV, str(target))
    repo = tmp_path / "Repo"
    repo.mkdir()

    def _fail_replace(src, dst, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(wi.os, "replace", _fail_replace)

    with pytest.raises(wi.WorkspaceIdentityError):
        wi.register_alias("repo", repo)
