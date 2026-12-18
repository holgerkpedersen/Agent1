"""Characterization tests for agent_core.llm.config.

Covers TASK_PROFILE_MAP completeness and DEFAULT_RETRY_PARAMS structure.
"""

from __future__ import annotations

from agent_core.llm.config import (
    TASK_PROFILE_MAP,
    DEFAULT_RETRY_PARAMS,
    ProfileType,
    TaskType,
)


class TestTaskProfileMap:
    def test_all_task_types_are_mapped(self):
        """Every TaskType enum member has an entry in the map."""
        for task_type in TaskType:
            assert task_type in TASK_PROFILE_MAP, f"{task_type} missing from map"

    def test_all_values_are_valid_profile_types(self):
        """All mapped values are valid ProfileType members."""
        for profile in TASK_PROFILE_MAP.values():
            assert isinstance(profile, ProfileType)

    def test_implement_maps_to_fast_codegen(self):
        assert TASK_PROFILE_MAP[TaskType.IMPLEMENT] == ProfileType.FAST_CODEGEN

    def test_fix_maps_to_fast_codegen(self):
        assert TASK_PROFILE_MAP[TaskType.FIX] == ProfileType.FAST_CODEGEN

    def test_analyze_maps_to_deep_analysis(self):
        assert TASK_PROFILE_MAP[TaskType.ANALYZE] == ProfileType.DEEP_ANALYSIS

    def test_optimize_maps_to_precise(self):
        assert TASK_PROFILE_MAP[TaskType.OPTIMIZE] == ProfileType.PRECISE


class TestDefaultRetryParams:
    def test_has_required_keys(self):
        expected_keys = {
            "base_delay",
            "max_retries",
            "timeout_multiplier",
            "token_limit_multiplier",
        }
        assert set(DEFAULT_RETRY_PARAMS.keys()) == expected_keys

    def test_values_are_positive_numbers(self):
        for key, value in DEFAULT_RETRY_PARAMS.items():
            assert isinstance(value, (int, float)), f"{key} is not numeric"
            assert value > 0, f"{key} should be positive"

    def test_max_retries_is_integer(self):
        assert isinstance(DEFAULT_RETRY_PARAMS["max_retries"], int)
