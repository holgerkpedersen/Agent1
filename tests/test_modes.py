"""Characterization tests for agent_core.modes.

Covers is_plan_mode, filter_tool_schemas, check_tool_allowed,
plan_mode_system_suffix, plan_mode_turn_note, and PLAN_MODE_TOOLS.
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
    plan_mode_system_suffix,
    plan_mode_turn_note,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
class TestConstants:
    def test_mode_build_value(self):
        assert MODE_BUILD == "build"

    def test_mode_plan_value(self):
        assert MODE_PLAN == "plan"

    def test_plan_mode_tools_is_frozenset(self):
        assert isinstance(PLAN_MODE_TOOLS, frozenset)

    def test_plan_mode_tools_contains_read_only(self):
        expected = {"search", "read", "list_files", "diff", "web_search"}
        assert expected.issubset(PLAN_MODE_TOOLS)

    def test_plan_mode_tools_excludes_write(self):
        assert "write" not in PLAN_MODE_TOOLS
        assert "edit" not in PLAN_MODE_TOOLS
        assert "fix" not in PLAN_MODE_TOOLS


# ---------------------------------------------------------------------------
# is_plan_mode
# ---------------------------------------------------------------------------
class TestIsPlanMode:
    def test_plan_returns_true(self):
        assert is_plan_mode("plan") is True

    def test_build_returns_false(self):
        assert is_plan_mode("build") is False

    def test_unknown_returns_false(self):
        assert is_plan_mode("unknown") is False

    def test_empty_string_returns_false(self):
        assert is_plan_mode("") is False


# ---------------------------------------------------------------------------
# filter_tool_schemas
# ---------------------------------------------------------------------------
class TestFilterToolSchemas:
    @pytest.fixture
    def schemas(self):
        return [
            {"function": {"name": "read"}},
            {"function": {"name": "write"}},
            {"function": {"name": "search"}},
            {"function": {"name": "edit"}},
            {"function": {"name": "list_files"}},
        ]

    def test_build_mode_returns_all(self, schemas):
        result = filter_tool_schemas(schemas, MODE_BUILD)
        assert len(result) == 5

    def test_plan_mode_filters_to_read_only(self, schemas):
        result = filter_tool_schemas(schemas, MODE_PLAN)
        names = {s["function"]["name"] for s in result}
        assert names == {"read", "search", "list_files"}

    def test_unknown_mode_returns_all(self, schemas):
        result = filter_tool_schemas(schemas, "whatever")
        assert len(result) == 5

    def test_empty_list(self):
        assert filter_tool_schemas([], MODE_PLAN) == []
        assert filter_tool_schemas([], MODE_BUILD) == []


# ---------------------------------------------------------------------------
# check_tool_allowed
# ---------------------------------------------------------------------------
class TestCheckToolAllowed:
    def test_read_allowed_in_plan_mode(self):
        assert check_tool_allowed("read", MODE_PLAN) is None

    def test_write_blocked_in_plan_mode(self):
        result = check_tool_allowed("write", MODE_PLAN)
        assert result is not None
        assert "plan mode" in result.lower()
        assert "write" in result.lower()

    def test_any_tool_allowed_in_build_mode(self):
        assert check_tool_allowed("write", MODE_BUILD) is None
        assert check_tool_allowed("edit", MODE_BUILD) is None
        assert check_tool_allowed("fix", MODE_BUILD) is None

    def test_case_insensitive_check(self):
        # Lowercased internally, so "WRITE" should also be blocked
        result = check_tool_allowed("WRITE", MODE_PLAN)
        assert result is not None


# ---------------------------------------------------------------------------
# plan_mode_system_suffix / plan_mode_turn_note
# ---------------------------------------------------------------------------
class TestPromptHelpers:
    def test_system_suffix_is_string(self):
        s = plan_mode_system_suffix()
        assert isinstance(s, str)
        assert "PLAN" in s
        assert "read-only" in s.lower()

    def test_turn_note_is_string(self):
        n = plan_mode_turn_note()
        assert isinstance(n, str)
        assert "PLAN MODE" in n
