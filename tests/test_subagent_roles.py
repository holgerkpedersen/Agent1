"""Characterization tests for agent_core.subagent_roles.

Covers SubagentRole, ROLES registry, get_role, role_names, validate_roles.
"""

from __future__ import annotations

import pytest

from agent_core.modes import MODE_BUILD, MODE_PLAN, PLAN_MODE_TOOLS
from agent_core.subagent_roles import (
    ROLES,
    SubagentRole,
    get_role,
    role_names,
    validate_roles,
)


class TestSubagentRole:
    def test_dataclass_is_frozen(self):
        role = ROLES["planner"]
        with pytest.raises(AttributeError):
            role.name = "changed"  # type: ignore[misc]

    def test_all_roles_have_required_fields(self):
        for name, role in ROLES.items():
            assert isinstance(role, SubagentRole)
            assert role.name == name
            assert role.title
            assert role.mode in (MODE_BUILD, MODE_PLAN)
            assert isinstance(role.tools_allowed, frozenset)
            assert role.system_prompt.strip()
            assert role.max_turns > 0


class TestRolesRegistry:
    def test_expected_roles_exist(self):
        expected = {
            "planner",
            "implementer",
            "tester",
            "debugger",
            "reviewer",
            "integrator",
            "researcher",
            "security",
            "documenter",
        }
        assert set(ROLES.keys()) == expected

    def test_read_only_roles_use_plan_mode(self):
        for role in ROLES.values():
            if role.read_only:
                assert role.mode == MODE_PLAN, (
                    f"{role.name} is read-only but not plan mode"
                )

    def test_mutating_roles_use_build_mode(self):
        for role in ROLES.values():
            if not role.read_only:
                assert role.mode == MODE_BUILD, (
                    f"{role.name} is mutating but not build mode"
                )

    def test_read_only_tools_subset_of_plan_mode_tools(self):
        for role in ROLES.values():
            if role.read_only:
                leaking = role.tools_allowed - PLAN_MODE_TOOLS
                assert not leaking, f"{role.name} has mutating tools: {leaking}"


class TestGetRole:
    def test_existing_role_case_insensitive(self):
        role = get_role("Planner")
        assert role is not None
        assert role.name == "planner"

    def test_unknown_role_returns_none(self):
        assert get_role("nonexistent") is None

    def test_empty_string_returns_none(self):
        assert get_role("") is None

    def test_none_input_returns_none(self):
        # The function handles (name or "").strip().lower()
        assert get_role(None) is None  # type: ignore[arg-type]

    def test_whitespace_stripped(self):
        role = get_role("  implementer  ")
        assert role is not None
        assert role.name == "implementer"


class TestRoleNames:
    def test_returns_sorted_list(self):
        names = role_names()
        assert isinstance(names, list)
        assert names == sorted(names)

    def test_contains_all_roles(self):
        names = role_names()
        assert set(names) == set(ROLES.keys())


class TestValidateRoles:
    def test_registry_is_valid(self):
        problems = validate_roles()
        assert problems == [], f"Registry has problems: {problems}"

    def test_all_tools_exist_in_nlp_tool_names(self):
        # This is checked by validate_roles, but let's verify explicitly
        from agent_core.tool_schemas import NLP_TOOL_NAMES

        for role in ROLES.values():
            unknown = role.tools_allowed - NLP_TOOL_NAMES
            assert not unknown, f"{role.name} has unknown tools: {unknown}"
