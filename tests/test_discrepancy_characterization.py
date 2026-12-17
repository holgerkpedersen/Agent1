"""Characterization tests for agent_core.discrepancy — document current behavior."""

import pytest
from agent_core.discrepancy import (
    Discrepancy,
    _Targets,
    clear_decision_cache,
    _active_decisions,
    _rel,
    _target_paths,
    _action_paths,
    _arg_text,
    _covering,
    _is_read_only_tool,
    check_decision_compliance,
    PLAN_MODE_DECISION_ID,
    GUARD_TAGS,
)


@pytest.fixture
def workspace(tmp_path):
    """Create a temporary workspace with a decisions file."""
    (tmp_path / ".decisions.json").write_text("[]")
    return tmp_path


class TestDiscrepancyDataclass:
    """Document Discrepancy dataclass behavior."""

    def test_str_format(self):
        """__str__ shows decision_id, type, severity, and tool."""
        d = Discrepancy(
            decision_id="001",
            decision_title="Test decision",
            action_tool="write_file",
            action_args={"path": "test.py"},
            discrepancy_type="contradiction",
            severity="critical",
        )
        result = str(d)
        assert "#001" in result
        assert "contradiction" in result
        assert "critical" in result
        assert "write_file" in result

    def test_suggestion_defaults_to_none(self):
        """suggestion field defaults to None."""
        d = Discrepancy(
            decision_id="001",
            decision_title="Test",
            action_tool="test",
            action_args={},
            discrepancy_type="blocked_action",
            severity="warning",
        )
        assert d.suggestion is None


class TestTargetsDataclass:
    """Document _Targets dataclass behavior."""

    def test_defaults(self):
        """_Targets defaults to empty paths and not a guard."""
        t = _Targets()
        assert t.paths == []
        assert t.is_guard is False

    def test_with_values(self):
        """_Targets can hold paths and guard flag."""
        t = _Targets(paths=["a.py", "b.py"], is_guard=True)
        assert len(t.paths) == 2
        assert t.is_guard is True


class TestClearDecisionCache:
    """Document cache clearing behavior."""

    def test_clears_cache(self, workspace):
        """clear_decision_cache empties the module-level cache."""
        # Prime the cache
        _active_decisions(workspace)
        clear_decision_cache()
        # Should not raise
        _active_decisions(workspace)


class TestActiveDecisions:
    """Document _active_decisions behavior and known bugs."""

    def test_returns_empty_on_missing_file(self, tmp_path):
        """Missing decisions file returns empty list."""
        result = _active_decisions(tmp_path)
        assert result == []

    def test_returns_empty_on_invalid_json(self, workspace):
        """Invalid JSON returns empty list (known bug: silent failure)."""
        (workspace / ".decisions.json").write_text("not json")
        clear_decision_cache()
        result = _active_decisions(workspace)
        assert result == []

    def test_returns_empty_on_non_list(self, workspace):
        """Non-list JSON returns empty list."""
        (workspace / ".decisions.json").write_text('{"key": "value"}')
        clear_decision_cache()
        result = _active_decisions(workspace)
        assert result == []

    def test_filters_active_only(self, workspace):
        """Only active decisions are returned."""
        decisions = [
            {"id": "001", "status": "active", "title": "Active"},
            {"id": "002", "status": "superseded", "title": "Superseded"},
            {"id": "003", "status": "archived", "title": "Archived"},
        ]
        import json
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()
        result = _active_decisions(workspace)
        assert len(result) == 1
        assert result[0]["id"] == "001"

    def test_defaults_to_active_when_status_missing(self, workspace):
        """Missing status field defaults to active."""
        decisions = [{"id": "001", "title": "No status"}]
        import json
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()
        result = _active_decisions(workspace)
        assert len(result) == 1

    def test_skips_non_dict_items(self, workspace):
        """Non-dict items in the list are skipped."""
        decisions = [
            {"id": "001", "status": "active"},
            "not a dict",
            123,
        ]
        import json
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()
        result = _active_decisions(workspace)
        assert len(result) == 1

    def test_caches_on_mtime_and_size(self, workspace):
        """Cache is keyed on file mtime and size."""
        decisions = [{"id": "001", "status": "active"}]
        import json
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        # First call populates cache
        result1 = _active_decisions(workspace)
        assert len(result1) == 1

        # Second call uses cache (same file)
        result2 = _active_decisions(workspace)
        assert len(result2) == 1


class TestRel:
    """Document _rel behavior."""

    def test_returns_none_on_empty(self, workspace):
        """Empty string returns None."""
        assert _rel(workspace, "") is None
        assert _rel(workspace, "   ") is None

    def test_normalizes_backslashes(self, workspace):
        """Backslashes are converted to forward slashes."""
        result = _rel(workspace, "dir\\file.py")
        assert "\\" not in result
        assert "/" in result or result == "dir/file.py"

    def test_strips_leading_dotslash(self, workspace):
        """Leading ./ is stripped."""
        result = _rel(workspace, "./file.py")
        assert not result.startswith("./")


class TestTargetPaths:
    """Document _target_paths behavior."""

    def test_extracts_affected_files(self, workspace):
        """Extracts paths from affected_files field."""
        decision = {
            "affected_files": ["file1.py", "file2.py"],
            "tags": [],
        }
        result = _target_paths(workspace, decision)
        assert len(result.paths) == 2
        assert result.is_guard is False

    def test_detects_guard_tags(self, workspace):
        """Detects self-modification-prevention tag."""
        decision = {
            "affected_files": ["security.py"],
            "tags": ["self-modification-prevention"],
        }
        result = _target_paths(workspace, decision)
        assert result.is_guard is True

    def test_extracts_paths_from_prose_for_guards(self, workspace):
        """Guard decisions also extract paths from title/context/decision."""
        decision = {
            "affected_files": [],
            "tags": ["self-modification-prevention"],
            "title": "Protect agent_core/security/ directory",
            "context": "",
            "decision": "",
        }
        result = _target_paths(workspace, decision)
        # Should extract path from prose
        assert len(result.paths) > 0

    def test_deduplicates_paths(self, workspace):
        """Duplicate paths are removed."""
        decision = {
            "affected_files": ["file.py", "file.py"],
            "tags": [],
        }
        result = _target_paths(workspace, decision)
        assert len(result.paths) == 1


class TestActionPaths:
    """Document _action_paths behavior."""

    def test_extracts_path_args(self, workspace):
        """Extracts paths from path-valued arguments."""
        args = {"path": "file.py", "other": "value"}
        result = _action_paths(workspace, "write_file", args)
        assert len(result) == 1

    def test_extracts_list_of_files(self, workspace):
        """Extracts multiple files from list arguments."""
        args = {"files": ["file1.py", "file2.py"]}
        result = _action_paths(workspace, "read_files", args)
        assert len(result) == 2

    def test_ignores_non_path_keys(self, workspace):
        """Non-path keys are ignored."""
        args = {"command": "ls", "content": "text"}
        result = _action_paths(workspace, "run", args)
        assert len(result) == 0

    def test_handles_multiple_path_keys(self, workspace):
        """Handles multiple path-valued keys."""
        args = {"path": "file1.py", "target": "file2.py"}
        result = _action_paths(workspace, "copy", args)
        assert len(result) == 2


class TestArgText:
    """Document _arg_text behavior."""

    def test_joins_string_values(self):
        """Joins all string values with spaces."""
        args = {"key1": "value1", "key2": "value2", "num": 123}
        result = _arg_text(args)
        assert "value1" in result
        assert "value2" in result
        # Numbers are not included
        assert "123" not in result

    def test_normalizes_backslashes(self):
        """Backslashes are converted to forward slashes."""
        args = {"path": "dir\\file.py"}
        result = _arg_text(args)
        assert "\\" not in result


class TestCovering:
    """Document _covering behavior."""

    def test_exact_match(self):
        """Exact path match returns the path."""
        target = "file.py"
        paths = ["file.py", "other.py"]
        result = _covering(target, paths)
        assert result == "file.py"

    def test_prefix_match(self):
        """Directory prefix match returns the directory."""
        target = "dir/file.py"
        paths = ["dir", "other"]
        result = _covering(target, paths)
        assert result == "dir"

    def test_no_match(self):
        """No match returns None."""
        target = "file.py"
        paths = ["other.py", "another.py"]
        result = _covering(target, paths)
        assert result is None

    def test_empty_paths(self):
        """Empty paths list returns None."""
        result = _covering("file.py", [])
        assert result is None


class TestIsReadOnlyTool:
    """Document _is_read_only_tool behavior."""

    def test_read_tools_are_read_only(self):
        """Known read-only tools return True."""
        # These are in PLAN_MODE_TOOLS
        assert _is_read_only_tool("read") is True
        assert _is_read_only_tool("list_files") is True
        assert _is_read_only_tool("search") is True

    def test_write_tools_are_not_read_only(self):
        """Write tools return False."""
        assert _is_read_only_tool("write_file") is False
        assert _is_read_only_tool("edit") is False

    def test_case_insensitive(self):
        """Tool name matching is case-insensitive."""
        assert _is_read_only_tool("READ") is True


class TestCheckDecisionCompliance:
    """Document check_decision_compliance behavior and known bugs."""

    def test_returns_empty_on_no_decisions(self, workspace):
        """No decisions means no discrepancies."""
        result = check_decision_compliance(
            workspace, "write_file", {"path": "test.py"}, "success"
        )
        assert result == []

    def test_detects_plan_mode_rejection(self, workspace):
        """Plan mode rejection creates a blocked_action discrepancy."""
        result = check_decision_compliance(
            workspace, "write_file", {"path": "test.py"}, "[plan mode] read-only"
        )
        assert len(result) == 1
        assert result[0].decision_id == PLAN_MODE_DECISION_ID
        assert result[0].discrepancy_type == "blocked_action"

    def test_plan_mode_rejection_returns_early(self, workspace):
        """Plan mode rejection does not check other decisions."""
        # Add a decision that would normally trigger
        import json
        decisions = [
            {
                "id": "001",
                "status": "active",
                "title": "Test",
                "affected_files": ["test.py"],
                "tags": [],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        result = check_decision_compliance(
            workspace, "write_file", {"path": "test.py"}, "[plan mode] read-only"
        )
        # Should only have the plan-mode discrepancy, not the decision one
        assert len(result) == 1

    def test_detects_guard_violation(self, workspace):
        """Writing to a guarded path creates a contradiction."""
        import json
        decisions = [
            {
                "id": "001",
                "status": "active",
                "title": "Protect security",
                "affected_files": ["security.py"],
                "tags": ["self-modification-prevention"],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        result = check_decision_compliance(
            workspace, "write_file", {"path": "security.py"}, "success"
        )
        assert len(result) == 1
        assert result[0].discrepancy_type == "contradiction"
        assert result[0].severity == "critical"

    def test_guard_allows_read_only_tools(self, workspace):
        """Reading a guarded path is allowed."""
        import json
        decisions = [
            {
                "id": "001",
                "status": "active",
                "title": "Protect security",
                "affected_files": ["security.py"],
                "tags": ["self-modification-prevention"],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        # Use "read" which is in PLAN_MODE_TOOLS
        result = check_decision_compliance(
            workspace, "read", {"path": "security.py"}, "success"
        )
        assert len(result) == 0

    def test_detects_unresolved_context(self, workspace):
        """Acting on a decision with open contradictions creates unresolved_context."""
        import json
        decisions = [
            {
                "id": "001",
                "status": "active",
                "title": "Test decision",
                "affected_files": ["test.py"],
                "tags": [],
                "contradictions": [{"issue": "conflict"}],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        result = check_decision_compliance(
            workspace, "write_file", {"path": "test.py"}, "success"
        )
        assert len(result) == 1
        assert result[0].discrepancy_type == "unresolved_context"

    def test_affected_files_parameter(self, workspace):
        """affected_files parameter is checked through same guards."""
        import json
        decisions = [
            {
                "id": "001",
                "status": "active",
                "title": "Protect security",
                "affected_files": ["security.py"],
                "tags": ["self-modification-prevention"],
            }
        ]
        (workspace / ".decisions.json").write_text(json.dumps(decisions))
        clear_decision_cache()

        result = check_decision_compliance(
            workspace,
            "run",
            {"command": "echo test"},
            "success",
            affected_files=["security.py"]
        )
        assert len(result) == 1


class TestConstants:
    """Document module constants."""

    def test_plan_mode_decision_id(self):
        """PLAN_MODE_DECISION_ID is 'plan-mode'."""
        assert PLAN_MODE_DECISION_ID == "plan-mode"

    def test_guard_tags(self):
        """GUARD_TAGS contains self-modification-prevention."""
        assert "self-modification-prevention" in GUARD_TAGS
