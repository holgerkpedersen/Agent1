"""Characterization tests for agent_core.file_protection — protected filename
and prefix matching plus the safe_remove / safe_rmtree choke points."""

from __future__ import annotations


import pytest

from agent_core.entities import SecurityViolationError
from agent_core.file_protection import (
    PROTECTED_FILENAMES,
    PROTECTED_PREFIXES,
    _rel_posix,
    is_protected,
    protected_targets,
    safe_remove,
    safe_rmtree,
)


@pytest.fixture()
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


# ── constants ────────────────────────────────────────────────────────────────


class TestConstants:
    def test_env_is_protected(self):
        assert ".env" in PROTECTED_FILENAMES

    def test_plans_json_is_protected(self):
        assert ".plans.json" in PROTECTED_FILENAMES

    def test_reports_prefix_present(self):
        assert "reports/" in PROTECTED_PREFIXES

    def test_sessions_prefix_present(self):
        assert ".sessions/" in PROTECTED_PREFIXES


# ── _rel_posix ───────────────────────────────────────────────────────────────


class TestRelPosix:
    def test_relative_path(self, workspace):
        assert _rel_posix("src/mod.py", workspace) == "src/mod.py"

    def test_absolute_under_workspace(self, workspace):
        abs_path = str(workspace / "a" / "b.txt")
        assert _rel_posix(abs_path, workspace) == "a/b.txt"

    def test_outside_workspace_raises(self, workspace):
        with pytest.raises(SecurityViolationError):
            _rel_posix("/etc/passwd", workspace)

    def test_dotdot_escape_raises(self, workspace):
        with pytest.raises(SecurityViolationError):
            _rel_posix("../outside.txt", workspace)


# ── is_protected ─────────────────────────────────────────────────────────────


class TestIsProtected:
    def test_env_file_protected(self, workspace):
        assert is_protected(".env", workspace) is True

    def test_nested_env_protected(self, workspace):
        # Any .env anywhere in the tree is protected (filename match).
        assert is_protected("sub/dir/.env", workspace) is True

    def test_plans_json_protected(self, workspace):
        assert is_protected(".plans.json", workspace) is True

    def test_plan_proposed_protected(self, workspace):
        assert is_protected("plan_proposed.md", workspace) is True

    def test_reports_file_protected(self, workspace):
        assert is_protected("reports/traces/t.jsonl", workspace) is True

    def test_reports_dir_itself_protected(self, workspace):
        assert is_protected("reports", workspace) is True

    def test_sessions_protected(self, workspace):
        assert is_protected(".sessions/abc/state.json", workspace) is True

    def test_worktrees_protected(self, workspace):
        assert is_protected(".worktrees/feature/x.py", workspace) is True

    def test_plan_executed_prefix_protected(self, workspace):
        assert is_protected("plan_executed_2026-01-01.md", workspace) is True

    def test_plan_executing_prefix_protected(self, workspace):
        assert is_protected("plan_executing_now.md", workspace) is True

    def test_normal_file_not_protected(self, workspace):
        assert is_protected("agent_core/agent.py", workspace) is False

    def test_readme_not_protected(self, workspace):
        assert is_protected("README.md", workspace) is False

    def test_env_like_name_not_protected(self, workspace):
        # .env.local is a different filename -> not protected.
        assert is_protected(".env.local", workspace) is False


# ── safe_remove ──────────────────────────────────────────────────────────────


class TestSafeRemove:
    def test_removes_unprotected_file(self, workspace):
        target = workspace / "temp.txt"
        target.write_text("x", encoding="utf-8")
        safe_remove(str(target), str(workspace))
        assert not target.exists()

    def test_refuses_protected_env(self, workspace):
        env_file = workspace / ".env"
        env_file.write_text("KEY=secret", encoding="utf-8")
        with pytest.raises(SecurityViolationError):
            safe_remove(str(env_file), str(workspace))
        assert env_file.exists()

    def test_refuses_reports_file(self, workspace):
        reports = workspace / "reports"
        reports.mkdir()
        trace = reports / "trace.jsonl"
        trace.write_text("{}", encoding="utf-8")
        with pytest.raises(SecurityViolationError):
            safe_remove(str(trace), str(workspace))
        assert trace.exists()


# ── safe_rmtree ──────────────────────────────────────────────────────────────


class TestSafeRmtree:
    def test_removes_unprotected_tree(self, workspace):
        tree = workspace / "build"
        (tree / "sub").mkdir(parents=True)
        (tree / "sub" / "f.txt").write_text("x", encoding="utf-8")
        safe_rmtree(str(tree), str(workspace))
        assert not tree.exists()

    def test_refuses_reports_tree(self, workspace):
        reports = workspace / "reports"
        reports.mkdir()
        (reports / "old.jsonl").write_text("{}", encoding="utf-8")
        with pytest.raises(SecurityViolationError):
            safe_rmtree(str(reports), str(workspace))
        assert reports.exists()

    def test_refuses_sessions_tree(self, workspace):
        sessions = workspace / ".sessions"
        sessions.mkdir()
        with pytest.raises(SecurityViolationError):
            safe_rmtree(str(sessions), str(workspace))
        assert sessions.exists()


# ── protected_targets ────────────────────────────────────────────────────────


class TestProtectedTargets:
    def test_filters_to_protected_only(self, workspace):
        paths = [".env", "agent.py", "reports/x.jsonl", "README.md"]
        result = protected_targets(paths, str(workspace))
        assert ".env" in result
        assert "reports/x.jsonl" in result
        assert "agent.py" not in result

    def test_empty_list_returns_empty(self, workspace):
        assert protected_targets([], str(workspace)) == []

    def test_out_of_tree_skipped_not_raised(self, workspace):
        # Out-of-tree targets raise SecurityViolationError inside is_protected;
        # protected_targets must swallow that and skip them.
        result = protected_targets(["/etc/passwd"], str(workspace))
        assert result == []
