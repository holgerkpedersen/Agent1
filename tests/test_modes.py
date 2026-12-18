"""Characterization tests for agent_core.modes.

Covers is_plan_mode, filter_tool_schemas, check_tool_allowed and the
PLAN_MODE_TOOLS constant.
"""

from __future__ import annotations

import pytest

from agent_core.modes import (
    MODE_BUILD,
    MODE_PLAN,
    PLAN_MODE_TOOLS,
    check_tool_allowed,
    filter_tool_schemas,
    is_plan_mode,
)


class TestIsPlanMode:
    def test_plan_mode_returns_true(self):
        assert is_plan_mode(MODE_PLAN) is True

    def test_build_mode_returns_false(self):
        assert is_plan_mode(MODE_BUILD) is False

    def test_unknown_mode_returns_false(self):
        assert is_plan_mode("unknown") is False


class TestFilterToolSchemas:
    @pytest.fixture
    def sample_schemas(self):
        return [
            {"type": "function", "function": {"name": "search"}},
            {"type": "function", "function": {"name": "write"}},
            {"type": "function", "function": {"name": "read"}},
            {"type": "function", "function": {"name": "run"}},
            {"type": "function", "function": {"name": "list_files"}},
        ]

    def test_build_mode_returns_all_schemas(self, sample_schemas):
        result = filter_tool_schemas(sample_schemas, MODE_BUILD)
        assert len(result) == 5

    def test_plan_mode_filters_to_readonly_only(self, sample_schemas):
        result = filter_tool_schemas(sample_schemas, MODE_PLAN)
        names = {s["function"]["name"] for s in result}
        assert names == {"search", "read", "list_files"}

    def test_unknown_mode_returns_all_schemas(self, sample_schemas):
        result = filter_tool_schemas(sample_schemas, "unknown")
        assert len(result) == 5


class TestCheckToolAllowed:
    def test_readonly_tool_allowed_in_plan_mode(self):
        result = check_tool_allowed("search", MODE_PLAN)
        assert result is None

    def test_write_tool_blocked_in_plan_mode(self):
        result = check_tool_allowed("write", MODE_PLAN)
        assert result is not None
        assert "plan mode" in result.lower()
        assert "write" in result

    def test_any_tool_allowed_in_build_mode(self):
        result = check_tool_allowed("write", MODE_BUILD)
        assert result is None


class TestPlanModeTools:
    def test_contains_expected_readonly_tools(self):
        expected = {"search", "read", "list_files", "diff", "web_search"}
        assert expected.issubset(PLAN_MODE_TOOLS)

    def test_does_not_contain_mutating_tools(self):
        mutating = {"write", "edit", "run", "git", "tests"}
        for tool in mutating:
            assert tool not in PLAN_MODE_TOOLS
