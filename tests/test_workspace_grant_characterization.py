"""Characterization tests for agent_core.workspace_grant — path helpers,
grant store, command scanning and refusal text."""

from __future__ import annotations

import json
import os

import pytest

from agent_core import workspace_grant as wg


# ── canonical / same_directory / is_under ───────────────────────────────────


class TestCanonical:
    def test_empty_returns_empty(self):
        assert wg.canonical("") == ""

    def test_none_like_returns_empty(self):
        assert wg.canonical(None) == ""  # type: ignore[arg-type]

    def test_whitespace_only_returns_empty(self):
        assert wg.canonical("   ") == ""

    def test_absolute_path_is_folded(self, tmp_path):
        result = wg.canonical(str(tmp_path))
        assert result == os.path.normcase(os.path.realpath(str(tmp_path)))

    def test_quotes_are_stripped(self, tmp_path):
        quoted = f'"{tmp_path}"'
        assert wg.canonical(quoted) == wg.canonical(str(tmp_path))

    def test_trailing_slash_normalized(self, tmp_path):
        with_slash = str(tmp_path) + os.sep
        assert wg.canonical(with_slash) == wg.canonical(str(tmp_path))


class TestSameDirectory:
    def test_same_path_true(self, tmp_path):
        assert wg.same_directory(str(tmp_path), str(tmp_path)) is True

    def test_different_paths_false(self, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        assert wg.same_directory(str(tmp_path), str(other)) is False

    def test_empty_inputs_false(self):
        assert wg.same_directory("", "") is False


class TestIsUnder:
    def test_child_true(self, tmp_path):
        child = tmp_path / "sub"
        child.mkdir()
        assert wg.is_under(str(child), str(tmp_path)) is True

    def test_same_dir_true(self, tmp_path):
        assert wg.is_under(str(tmp_path), str(tmp_path)) is True

    def test_parent_false(self, tmp_path):
        assert wg.is_under(str(tmp_path.parent), str(tmp_path)) is False

    def test_sibling_prefix_false(self, tmp_path):
        base = tmp_path / "Agent1"
        base.mkdir()
        sibling = tmp_path / "Agent1x"
        sibling.mkdir()
        assert wg.is_under(str(sibling), str(base)) is False

    def test_empty_root_false(self, tmp_path):
        assert wg.is_under(str(tmp_path), "") is False


class TestWithinAny:
    def test_inside_first_root_true(self, tmp_path):
        roots = [str(tmp_path)]
        child = tmp_path / "x"
        child.mkdir()
        assert wg.within_any(str(child), roots) is True

    def test_outside_all_roots_false(self, tmp_path):
        other = tmp_path.parent
        assert wg.within_any(str(other), [str(tmp_path)]) is False

    def test_empty_roots_false(self, tmp_path):
        assert wg.within_any(str(tmp_path), []) is False


class TestCoveredByAny:
    def test_inside_true(self, tmp_path):
        child = tmp_path / "sub"
        child.mkdir()
        assert wg.covered_by_any(str(child), [str(tmp_path)]) is True

    def test_ancestor_true(self, tmp_path):
        # The parent of the root is an ancestor -> covered.
        assert wg.covered_by_any(str(tmp_path.parent), [str(tmp_path)]) is True

    def test_unrelated_false(self, tmp_path):
        # A path with no relation to the root (not descendant, not ancestor).
        unrelated = tmp_path.parent / "unrelated_dir"
        unrelated.mkdir()
        assert wg.covered_by_any(str(unrelated), [str(tmp_path)]) is False

    def test_descendant_true(self, tmp_path):
        # covered_by_any is bidirectional: descendants of the root are covered.
        child = tmp_path / "sub"
        child.mkdir()
        assert wg.covered_by_any(str(child), [str(tmp_path)]) is True


# ── default_exempt_paths ────────────────────────────────────────────────────


class TestDefaultExemptPaths:
    def test_returns_list_of_existing_dirs(self):
        paths = wg.default_exempt_paths()
        assert isinstance(paths, list)
        for p in paths:
            assert os.path.isdir(p)

    def test_state_dir_included_when_exists(self, tmp_path):
        state = tmp_path / "state"
        state.mkdir()
        paths = wg.default_exempt_paths(str(state))
        assert str(state) in [os.path.realpath(p) for p in paths] or any(
            os.path.realpath(p) == os.path.realpath(str(state)) for p in paths
        )


# ── grant store ─────────────────────────────────────────────────────────────


class TestLoadGrants:
    def test_missing_file_returns_empty(self, tmp_path):
        assert wg.load_grants(str(tmp_path / "nope.json")) == []

    def test_none_returns_empty(self):
        assert wg.load_grants(None) == []

    def test_corrupt_json_returns_empty(self, tmp_path):
        f = tmp_path / "grants.json"
        f.write_text("{not json", encoding="utf-8")
        assert wg.load_grants(str(f)) == []

    def test_wrong_version_returns_empty(self, tmp_path):
        f = tmp_path / "grants.json"
        f.write_text(json.dumps({"version": 999, "grants": []}), encoding="utf-8")
        assert wg.load_grants(str(f)) == []

    def test_valid_file_returns_grants(self, tmp_path):
        f = tmp_path / "grants.json"
        payload = {"version": wg.GRANT_VERSION, "grants": [{"path": "/tmp/x"}]}
        f.write_text(json.dumps(payload), encoding="utf-8")
        result = wg.load_grants(str(f))
        assert len(result) == 1
        assert result[0]["path"] == "/tmp/x"


class TestAddRemoveClearGrants:
    def test_add_and_load_roundtrip(self, tmp_path):
        f = str(tmp_path / "grants.json")
        target = tmp_path / "repo"
        target.mkdir()
        wg.add_grant(f, str(target))
        paths = wg.granted_paths(f)
        assert len(paths) == 1

    def test_add_idempotent(self, tmp_path):
        f = str(tmp_path / "grants.json")
        target = tmp_path / "repo"
        target.mkdir()
        wg.add_grant(f, str(target))
        wg.add_grant(f, str(target))
        assert len(wg.granted_paths(f)) == 1

    def test_add_rejects_missing_dir(self, tmp_path):
        f = str(tmp_path / "grants.json")
        with pytest.raises(ValueError):
            wg.add_grant(f, str(tmp_path / "nonexistent"))

    def test_remove_existing_true(self, tmp_path):
        f = str(tmp_path / "grants.json")
        target = tmp_path / "repo"
        target.mkdir()
        wg.add_grant(f, str(target))
        assert wg.remove_grant(f, str(target)) is True
        assert wg.granted_paths(f) == []

    def test_remove_missing_false(self, tmp_path):
        f = str(tmp_path / "grants.json")
        assert wg.remove_grant(f, "/no/such/dir") is False

    def test_clear_returns_count(self, tmp_path):
        f = str(tmp_path / "grants.json")
        t1 = tmp_path / "a"
        t2 = tmp_path / "b"
        t1.mkdir()
        t2.mkdir()
        wg.add_grant(f, str(t1))
        wg.add_grant(f, str(t2))
        assert wg.clear_grants(f) == 2
        assert wg.granted_paths(f) == []


class TestIsGranted:
    def test_granted_child_true(self, tmp_path):
        f = str(tmp_path / "grants.json")
        root = tmp_path / "repo"
        root.mkdir()
        wg.add_grant(f, str(root))
        child = root / "sub"
        child.mkdir()
        assert wg.is_granted(str(child), f) is True

    def test_not_granted_false(self, tmp_path):
        f = str(tmp_path / "grants.json")
        root = tmp_path / "repo"
        root.mkdir()
        wg.add_grant(f, str(root))
        other = tmp_path / "other"
        other.mkdir()
        assert wg.is_granted(str(other), f) is False


# ── command scanning ────────────────────────────────────────────────────────


class TestIsWindowsSwitch:
    def test_slash_n_true(self):
        assert wg._is_windows_switch("/n") is True

    def test_slash_c_value_true(self):
        assert wg._is_windows_switch('/c:"passed"') is True

    def test_usr_bin_false(self):
        assert wg._is_windows_switch("/usr/bin/python") is False

    def test_unc_false(self):
        assert wg._is_windows_switch("//host/share") is False


class TestLooksLikePath:
    def test_absolute_true(self, tmp_path):
        assert wg._looks_like_path(str(tmp_path)) is True

    def test_bare_word_false(self):
        assert wg._looks_like_path("hello") is False

    def test_dotdot_relative_true(self):
        assert wg._looks_like_path("../foo") is True


class TestWalkPathTokens:
    def test_finds_absolute_paths(self, tmp_path):
        cmd = f"python -m pytest {tmp_path / 'tests'}"
        tokens = list(wg._walk_path_tokens(cmd))
        assert any(str(tmp_path) in t for t in tokens)

    def test_ignores_bare_words(self):
        tokens = list(wg._walk_path_tokens("echo hello world"))
        assert tokens == []


class TestFindScopeViolation:
    def test_no_roots_returns_none(self, tmp_path):
        assert wg.find_scope_violation(f"cd {tmp_path}", []) is None

    def test_inside_root_no_violation(self, tmp_path):
        root = str(tmp_path)
        cmd = f"python -m pytest {tmp_path / 'tests'}"
        result = wg.find_scope_violation(cmd, [root], base_dir=root)
        assert result is None

    def test_outside_root_violation(self, tmp_path):
        root = tmp_path / "allowed"
        root.mkdir()
        outside = tmp_path / "forbidden"
        outside.mkdir()
        cmd = f"cat {outside / 'secret.txt'}"
        result = wg.find_scope_violation(cmd, [str(root)], base_dir=str(root))
        assert result is not None
        assert str(outside) in result.resolved or "forbidden" in result.token

    def test_exempt_path_allowed(self, tmp_path):
        root = tmp_path / "allowed"
        root.mkdir()
        exempt = tmp_path / "exempt"
        exempt.mkdir()
        cmd = f"ls {exempt}"
        result = wg.find_scope_violation(
            cmd, [str(root)], base_dir=str(root), exempt_paths=[str(exempt)]
        )
        assert result is None


# ── refusal text ────────────────────────────────────────────────────────────


class TestRefusalMessage:
    def test_contains_error_prefix(self):
        v = wg.WorkspaceScopeViolation("/x/y", "/x/y")
        msg = wg.refusal_message(v, "/root", None)
        assert "Error:" in msg or "workspace" in msg.lower()

    def test_names_the_grant_command(self):
        v = wg.WorkspaceScopeViolation("/other/repo", "/other/repo")
        msg = wg.refusal_message(v, "/my/root", None)
        assert "workspace grant" in msg


class TestSummaryLines:
    def test_empty_when_no_grants(self, tmp_path):
        f = str(tmp_path / "grants.json")
        assert wg.summary_lines(f) == []

    def test_lists_grants(self, tmp_path):
        f = str(tmp_path / "grants.json")
        root = tmp_path / "repo"
        root.mkdir()
        wg.add_grant(f, str(root))
        lines = wg.summary_lines(f)
        assert len(lines) >= 1
