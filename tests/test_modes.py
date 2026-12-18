"""Characterization tests for agent_core.modes."""

from __future__ import annotations

from agent_core.modes import (
    MODE_BUILD,
    MODE_PLAN,
    PLAN_MODE_TOOLS,
    is_plan_mode,
    filter_tool_schemas,
    check_tool_allowed,
    plan_mode_system_suffix,
    plan_mode_turn_note,
)


class TestConstants:
    def test_mode_values(self):
        assert MODE_BUILD == "build"
        assert MODE_PLAN == "plan"

    def test_plan_mode_tools_is_frozenset(self):
        assert isinstance(PLAN_MODE_TOOLS, frozenset)

    def test_plan_mode_tools_contains_read_only_tools(self):
        expected = {"search", "read", "list_files", "diff", "web_search"}
        assert expected.issubset(PLAN_MODE_TOOLS)


class TestIsPlanMode:
    def test_plan_mode_true(self):
        assert is_plan_mode(MODE_PLAN) is True

    def test_build_mode_false(self):
        assert is_plan_mode(MODE_BUILD) is False

    def test_unknown_mode_false(self):
        assert is_plan_mode("unknown") is False


class TestFilterToolSchemas:
    def test_build_mode_returns_all(self):
        schemas = [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
            {"function": {"name": "search"}},
        ]
        result = filter_tool_schemas(schemas, MODE_BUILD)
        assert len(result) == 3

    def test_plan_mode_filters_to_read_only(self):
        schemas = [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
            {"function": {"name": "search"}},
            {"function": {"name": "run"}},
        ]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        names = {s["function"]["name"] for s in result}
        assert names == {"read", "search"}

    def test_plan_mode_excludes_mutating_tools(self):
        schemas = [
            {"function": {"name": "write"}},
            {"function": {"name": "edit"}},
            {"function": {"name": "run"}},
        ]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        assert len(result) == 0


class TestCheckToolAllowed:
    def test_build_mode_allows_all(self):
        assert check_tool_allowed("read", MODE_BUILD) is None
        assert check_tool_allowed("write", MODE_BUILD) is None

    def test_plan_mode_blocks_write(self):
        result = check_tool_allowed("write", MODE_PLAN)
        assert result is not None
        assert "blocked" in result.lower()

    def test_plan_mode_allows_read(self):
        assert check_tool_allowed("read", MODE_PLAN) is None

    def test_case_insensitive(self):
        assert check_tool_allowed("READ", MODE_PLAN) is None
        assert check_tool_allowed("WRITE", MODE_PLAN) is not None


class TestPlanModeMessages:
    def test_system_suffix_mentions_plan_mode(self):
        suffix = plan_mode_system_suffix()
        assert "PLAN" in suffix or "plan" in suffix
        assert "read-only" in suffix.lower()

    def test_turn_note_mentions_plan_mode(self):
        note = plan_mode_turn_note()
        assert "PLAN MODE" in note or "plan mode" in note.lower()
