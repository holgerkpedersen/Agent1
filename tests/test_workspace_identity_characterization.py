"""Characterization tests for agent_core.workspace_identity — alias registry,
canonical comparison, mention detection and advice text."""

from __future__ import annotations

import json
import os

import pytest

from agent_core import workspace_identity as wi


# ── canonical / normalize_alias ─────────────────────────────────────────────


class TestCanonical:
    def test_empty_returns_empty(self):
        assert wi.canonical("") == ""

    def test_none_returns_empty(self):
        assert wi.canonical(None) == ""

    def test_absolute_path_folded(self, tmp_path):
        result = wi.canonical(str(tmp_path))
        expected = os.path.normcase(os.path.realpath(str(tmp_path))).lower()
        assert result == expected

    def test_trailing_separator_normalized(self, tmp_path):
        with_sep = str(tmp_path) + os.sep
        assert wi.canonical(with_sep) == wi.canonical(str(tmp_path))

    def test_case_insensitive(self, tmp_path):
        upper = str(tmp_path).upper()
        lower = str(tmp_path).lower()
        # On Windows these should match; on POSIX normcase is a no-op but
        # the module applies .lower() explicitly.
        assert wi.canonical(upper) == wi.canonical(lower)


class TestNormalizeAlias:
    def test_empty_returns_empty(self):
        assert wi.normalize_alias("") == ""

    def test_none_returns_empty(self):
        assert wi.normalize_alias(None) == ""

    def test_case_folded(self):
        assert wi.normalize_alias("Agent1") == "agent1"

    def test_separators_replaced(self):
        assert wi.normalize_alias("a/b\\c") == "a-b-c"

    def test_strips_leading_trailing_dashes(self):
        assert wi.normalize_alias("-foo-") == "foo"


# ── _parse_env_aliases ──────────────────────────────────────────────────────


class TestParseEnvAliases:
    def test_empty_string_returns_empty_dict(self):
        assert wi._parse_env_aliases("") == {}

    def test_single_pair(self):
        result = wi._parse_env_aliases("foo=/bar")
        assert result == {"foo": "/bar"}

    def test_multiple_pairs_semicolon(self):
        result = wi._parse_env_aliases("a=1;b=2")
        assert result == {"a": "1", "b": "2"}

    def test_multiple_pairs_comma(self):
        result = wi._parse_env_aliases("a=1,b=2")
        assert result == {"a": "1", "b": "2"}

    def test_malformed_pair_skipped(self):
        # No '=' sign -> skipped.
        result = wi._parse_env_aliases("badpair;good=val")
        assert "badpair" not in result
        assert result.get("good") == "val"

    def test_empty_name_skipped(self):
        result = wi._parse_env_aliases("=path")
        assert result == {}


# ── load_user_aliases ───────────────────────────────────────────────────────


class TestLoadUserAliases:
    def test_missing_file_returns_empty(self, tmp_path):
        assert wi.load_user_aliases(tmp_path / "nope.json") == {}

    def test_corrupt_json_returns_empty(self, tmp_path):
        f = tmp_path / "aliases.json"
        f.write_text("{not json", encoding="utf-8")
        assert wi.load_user_aliases(f) == {}

    def test_flat_dict_accepted(self, tmp_path):
        f = tmp_path / "aliases.json"
        f.write_text(json.dumps({"kanban": "/dev/kanban"}), encoding="utf-8")
        result = wi.load_user_aliases(f)
        assert result.get("kanban") == "/dev/kanban"

    def test_wrapped_aliases_key_accepted(self, tmp_path):
        f = tmp_path / "aliases.json"
        payload = {"aliases": {"strata": "/dev/strata"}}
        f.write_text(json.dumps(payload), encoding="utf-8")
        result = wi.load_user_aliases(f)
        assert result.get("strata") == "/dev/strata"

    def test_non_dict_value_skipped(self, tmp_path):
        f = tmp_path / "aliases.json"
        f.write_text(json.dumps({"good": "/path", "bad": 123}), encoding="utf-8")
        result = wi.load_user_aliases(f)
        assert "good" in result
        assert "bad" not in result


# ── alias_table ─────────────────────────────────────────────────────────────


class TestAliasTable:
    def test_builtin_aliases_present(self):
        table = wi.alias_table(env={}, user_aliases={})
        # BUILTIN_ALIASES should include agent1, agent, kanban, strata.
        assert "agent1" in table or "agent" in table

    def test_env_overrides_builtin(self, tmp_path):
        env = {"AGENT_WORKSPACE_ALIASES": f"agent1={tmp_path}"}
        table = wi.alias_table(env=env, user_aliases={})
        assert os.path.realpath(table.get("agent1", "")) == os.path.realpath(
            str(tmp_path)
        )

    def test_user_file_wins_over_env(self, tmp_path):
        env = {"AGENT_WORKSPACE_ALIASES": "foo=/from/env"}
        user = {"foo": str(tmp_path)}
        table = wi.alias_table(env=env, user_aliases=user)
        assert os.path.realpath(table.get("foo", "")) == os.path.realpath(str(tmp_path))

    def test_group_override_moves_all_synonyms(self, tmp_path):
        # Overriding 'agent1' should also move 'agent' (same group).
        env = {"AGENT_WORKSPACE_ALIASES": f"agent1={tmp_path}"}
        table = wi.alias_table(env=env, user_aliases={})
        assert os.path.realpath(table.get("agent", "")) == os.path.realpath(
            str(tmp_path)
        )


# ── register_alias / unregister_alias ───────────────────────────────────────


class TestRegisterUnregister:
    def test_register_and_resolve_roundtrip(self, tmp_path, monkeypatch):
        alias_file = tmp_path / "workspaces.json"
        monkeypatch.setenv("AGENT_WORKSPACE_ALIAS_FILE", str(alias_file))
        target = tmp_path / "repo"
        target.mkdir()
        wi.register_alias("testws", str(target))
        resolved = wi.resolve_alias("testws")
        assert os.path.realpath(resolved) == os.path.realpath(str(target))

    def test_register_rejects_empty_name(self, tmp_path, monkeypatch):
        alias_file = tmp_path / "workspaces.json"
        monkeypatch.setenv("AGENT_WORKSPACE_ALIAS_FILE", str(alias_file))
        target = tmp_path / "repo"
        target.mkdir()
        with pytest.raises(wi.WorkspaceIdentityError):
            wi.register_alias("", str(target))

    def test_register_rejects_non_directory(self, tmp_path, monkeypatch):
        alias_file = tmp_path / "workspaces.json"
        monkeypatch.setenv("AGENT_WORKSPACE_ALIAS_FILE", str(alias_file))
        with pytest.raises(wi.WorkspaceIdentityError):
            wi.register_alias("testws", str(tmp_path / "nonexistent"))

    def test_unregister_existing_true(self, tmp_path, monkeypatch):
        alias_file = tmp_path / "workspaces.json"
        monkeypatch.setenv("AGENT_WORKSPACE_ALIAS_FILE", str(alias_file))
        target = tmp_path / "repo"
        target.mkdir()
        wi.register_alias("todelete", str(target))
        assert wi.unregister_alias("todelete") is True

    def test_unregister_missing_false(self, tmp_path, monkeypatch):
        alias_file = tmp_path / "workspaces.json"
        monkeypatch.setenv("AGENT_WORKSPACE_ALIAS_FILE", str(alias_file))
        assert wi.unregister_alias("nosuchalias") is False


# ── workspace_name / primary_alias ──────────────────────────────────────────


class TestWorkspaceName:
    def test_empty_path_returns_empty(self):
        assert wi.workspace_name("") == ""

    def test_none_path_returns_empty(self):
        assert wi.workspace_name(None) == ""

    def test_unregistered_path_returns_empty(self, tmp_path):
        # A path with no alias pointing at it.
        result = wi.workspace_name(str(tmp_path), env={}, user_aliases={})
        assert result == ""


class TestPrimaryAlias:
    def test_builtin_primary_true(self):
        # 'agent1' is the first name in its group -> primary.
        assert wi.primary_alias("agent1") is True

    def test_builtin_synonym_false(self):
        # 'agent' is a synonym of 'agent1' -> not primary.
        assert wi.primary_alias("agent") is False

    def test_unknown_name_false(self):
        assert wi.primary_alias("nosuchalias") is False


# ── describe_identity / WorkspaceIdentity ───────────────────────────────────


class TestDescribeIdentity:
    def test_empty_path_gives_empty_identity(self):
        ident = wi.describe_identity("")
        assert ident.path == ""
        assert ident.name == ""

    def test_label_falls_back_to_basename(self, tmp_path):
        repo = tmp_path / "myrepo"
        repo.mkdir()
        ident = wi.describe_identity(str(repo), env={}, user_aliases={})
        # No alias registered -> label should be the directory name.
        assert ident.label == "myrepo"


# ── mentioned_workspaces / mention_advice ───────────────────────────────────


class TestMentionedWorkspaces:
    def test_empty_text_returns_empty(self):
        assert wi.mentioned_workspaces("", env={}, user_aliases={}) == []

    def test_no_alias_mentioned_returns_empty(self):
        result = wi.mentioned_workspaces("hello world", env={}, user_aliases={})
        assert result == []

    def test_builtin_alias_mentioned_when_dir_exists(self, tmp_path, monkeypatch):
        # Point the builtin 'kanban' alias at a real directory.
        kanban_dir = tmp_path / "kanban"
        kanban_dir.mkdir()
        env = {"AGENT_WORKSPACE_ALIASES": f"kanban={kanban_dir}"}
        result = wi.mentioned_workspaces(
            "check the kanban board", env=env, user_aliases={}, current=str(tmp_path)
        )
        # Should find 'kanban' since it's mentioned and the dir exists.
        names = [i.name for i in result]
        assert "kanban" in names


class TestMentionAdvice:
    def test_empty_text_returns_empty(self):
        assert wi.mention_advice("", env={}, user_aliases={}) == ""

    def test_no_mention_returns_empty(self):
        assert wi.mention_advice("just some text", env={}, user_aliases={}) == ""

    def test_mention_of_other_workspace_produces_advice(self, tmp_path):
        other = tmp_path / "other_repo"
        other.mkdir()
        current = tmp_path / "current_repo"
        current.mkdir()
        env = {"AGENT_WORKSPACE_ALIASES": f"other={other}"}
        advice = wi.mention_advice(
            "look at other", current=str(current), env=env, user_aliases={}
        )
        assert "other" in advice.lower() or str(other) in advice
