"""Characterization tests for agent_core.modes.

Covers plan mode enforcement and tool filtering.
"""

from __future__ import annotations


from agent_core.modes import (
    MODE_BUILD,
    MODE_PLAN,
    PLAN_MODE_TOOLS,
    check_tool_allowed,
    filter_tool_schemas,
    is_plan_mode,
    plan_mode_system_suffix,
    plan_mode_turn_note,
)


class TestConstants:
    def test_mode_build_constant(self):
        assert MODE_BUILD == "build"

    def test_mode_plan_constant(self):
        assert MODE_PLAN == "plan"

    def test_plan_mode_tools_is_frozenset(self):
        assert isinstance(PLAN_MODE_TOOLS, frozenset)

    def test_plan_mode_tools_contains_expected(self):
        expected = {
            "search",
            "read",
            "list_files",
            "diff",
            "web_search",
            "definitions",
            "references",
            "jev_decide",
            "speculate",
            "read_skill",
            "delegate",
        }
        assert PLAN_MODE_TOOLS == expected


class TestIsPlanMode:
    def test_plan_mode_returns_true(self):
        assert is_plan_mode(MODE_PLAN) is True

    def test_build_mode_returns_false(self):
        assert is_plan_mode(MODE_BUILD) is False

    def test_unknown_mode_returns_false(self):
        assert is_plan_mode("unknown") is False


class TestFilterToolSchemas:
    def test_build_mode_returns_all_schemas(self):
        schemas = [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
            {"function": {"name": "edit"}},
        ]
        result = filter_tool_schemas(schemas, MODE_BUILD)
        assert len(result) == 3

    def test_plan_mode_filters_to_readonly(self):
        schemas = [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
            {"function": {"name": "edit"}},
            {"function": {"name": "search"}},
        ]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        assert len(result) == 2
        names = {s["function"]["name"] for s in result}
        assert names == {"read", "search"}

    def test_plan_mode_returns_empty_if_no_readonly(self):
        schemas = [
            {"function": {"name": "write"}},
            {"function": {"name": "edit"}},
        ]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        assert len(result) == 0

    def test_unknown_mode_behaves_like_build(self):
        schemas = [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
        ]
        result = filter_tool_schemas(schemas, "unknown")
        assert len(result) == 2


class TestCheckToolAllowed:
    def test_build_mode_allows_any_tool(self):
        assert check_tool_allowed("read", MODE_BUILD) is None
        assert check_tool_allowed("write", MODE_BUILD) is None

    def test_plan_mode_allows_readonly_tools(self):
        assert check_tool_allowed("read", MODE_PLAN) is None
        assert check_tool_allowed("search", MODE_PLAN) is None
        assert check_tool_allowed("list_files", MODE_PLAN) is None

    def test_plan_mode_blocks_write_tools(self):
        result = check_tool_allowed("write", MODE_PLAN)
        assert result is not None
        assert "plan mode" in result.lower()
        assert "write" in result.lower()

    def test_plan_mode_blocks_edit_tools(self):
        result = check_tool_allowed("edit", MODE_PLAN)
        assert result is not None
        assert "plan mode" in result.lower()

    def test_plan_mode_case_insensitive(self):
        result = check_tool_allowed("WRITE", MODE_PLAN)
        assert result is not None
        # Should be lowered in the message
        assert "write" in result.lower()


class TestPlanModeSystemSuffix:
    def test_returns_nonempty_string(self):
        suffix = plan_mode_system_suffix()
        assert isinstance(suffix, str)
        assert len(suffix) > 0

    def test_mentions_plan_mode(self):
        suffix = plan_mode_system_suffix()
        assert "PLAN" in suffix or "plan" in suffix.lower()

    def test_mentions_readonly(self):
        suffix = plan_mode_system_suffix()
        assert "read-only" in suffix.lower()


class TestPlanModeTurnNote:
    def test_returns_nonempty_string(self):
        note = plan_mode_turn_note()
        assert isinstance(note, str)
        assert len(note) > 0

    def test_mentions_plan_mode(self):
        note = plan_mode_turn_note()
        assert "PLAN MODE" in note or "plan mode" in note.lower()

    def test_mentions_readonly(self):
        note = plan_mode_turn_note()
        assert "read-only" in note.lower()
