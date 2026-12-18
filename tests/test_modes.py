"""Characterization tests for agent_core.modes (session modes: build vs plan).

Covers the read-only enforcement contract of plan mode: schema filtering,
runtime tool rejection, and the prompt suffixes/notes.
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


def _schema(name: str) -> dict:
    return {"function": {"name": name}}


# ---------------------------------------------------------------------------
# is_plan_mode
# ---------------------------------------------------------------------------
class TestIsPlanMode:
    def test_plan_tag_is_plan(self):
        assert is_plan_mode(MODE_PLAN) is True

    def test_build_tag_is_not_plan(self):
        assert is_plan_mode(MODE_BUILD) is False

    def test_unknown_tag_fails_safe_to_build(self):
        assert is_plan_mode("whatever") is False

    def test_empty_string_is_not_plan(self):
        assert is_plan_mode("") is False


# ---------------------------------------------------------------------------
# PLAN_MODE_TOOLS allowlist
# ---------------------------------------------------------------------------
class TestPlanModeTools:
    def test_read_only_tools_present(self):
        for tool in ("search", "read", "list_files", "diff", "web_search"):
            assert tool in PLAN_MODE_TOOLS

    def test_mutating_tools_absent(self):
        for tool in ("write", "edit", "fix", "run", "git", "tests", "analyze"):
            assert tool not in PLAN_MODE_TOOLS

    def test_is_frozenset(self):
        assert isinstance(PLAN_MODE_TOOLS, frozenset)


# ---------------------------------------------------------------------------
# filter_tool_schemas
# ---------------------------------------------------------------------------
class TestFilterToolSchemas:
    def test_build_mode_returns_full_list(self):
        schemas = [_schema("read"), _schema("write")]
        result = filter_tool_schemas(schemas, MODE_BUILD)
        assert len(result) == 2

    def test_unknown_mode_fails_safe_to_full_list(self):
        schemas = [_schema("read"), _schema("write")]
        result = filter_tool_schemas(schemas, "mystery")
        assert len(result) == 2

    def test_plan_mode_keeps_only_read_only(self):
        schemas = [_schema("read"), _schema("write"), _schema("search")]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        names = {s["function"]["name"] for s in result}
        assert names == {"read", "search"}

    def test_plan_mode_drops_mutating_tools(self):
        schemas = [_schema("write"), _schema("edit"), _schema("run")]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        assert result == []

    def test_does_not_mutate_input_list(self):
        schemas = [_schema("read"), _schema("write")]
        filter_tool_schemas(schemas, MODE_BUILD)
        assert len(schemas) == 2

    def test_schema_without_function_key_dropped_in_plan(self):
        schemas = [{"name": "read"}, _schema("read")]
        result = filter_tool_schemas(schemas, MODE_PLAN)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# check_tool_allowed — runtime choke point
# ---------------------------------------------------------------------------
class TestCheckToolAllowed:
    def test_write_blocked_in_plan_mode(self):
        msg = check_tool_allowed("write", MODE_PLAN)
        assert msg is not None
        assert "plan mode" in msg.lower()
        assert "write" in msg

    def test_read_allowed_in_plan_mode(self):
        assert check_tool_allowed("read", MODE_PLAN) is None

    def test_case_insensitive_rejection(self):
        # A hallucinated 'WRITE' must still be blocked
        msg = check_tool_allowed("WRITE", MODE_PLAN)
        assert msg is not None
        assert "write" in msg  # rejection names the lowered tool

    def test_any_tool_allowed_in_build_mode(self):
        assert check_tool_allowed("write", MODE_BUILD) is None
        assert check_tool_allowed("run", MODE_BUILD) is None

    def test_unknown_mode_allows_everything(self):
        assert check_tool_allowed("write", "mystery") is None

    def test_rejection_message_mentions_switch_back(self):
        msg = check_tool_allowed("fix", MODE_PLAN)
        assert "mode build" in msg


# ---------------------------------------------------------------------------
# Prompt text helpers
# ---------------------------------------------------------------------------
class TestPromptHelpers:
    def test_system_suffix_mentions_plan_and_tasks(self):
        suffix = plan_mode_system_suffix()
        assert "PLAN" in suffix
        assert "## Tasks" in suffix
        assert "- [T1]" in suffix

    def test_system_suffix_lists_allowed_roles(self):
        suffix = plan_mode_system_suffix()
        for role in ("implementer", "tester", "reviewer"):
            assert role in suffix

    def test_turn_note_mentions_read_only(self):
        note = plan_mode_turn_note()
        assert "PLAN MODE" in note
        assert "Read-only" in note or "read-only" in note.lower()
