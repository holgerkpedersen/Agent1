"""Characterization tests for agent_core.llm.task_type.

Covers infer_task_type keyword classification and the TaskType enum.
"""

from __future__ import annotations


from agent_core.llm.task_type import infer_task_type, TaskType


class TestInferTaskType:
    def test_fix_keywords(self):
        assert infer_task_type("fix this bug") == TaskType.FIX
        assert infer_task_type("there is an error in the code") == TaskType.FIX
        assert infer_task_type("traceback shows crash") == TaskType.FIX

    def test_analyze_keywords(self):
        assert infer_task_type("run pytest and check coverage") == TaskType.ANALYZE
        assert infer_task_type("analyze this module") == TaskType.ANALYZE
        assert infer_task_type("explain why this fails") == TaskType.ANALYZE

    def test_optimize_keywords(self):
        assert infer_task_type("optimize the slow query") == TaskType.OPTIMIZE
        assert infer_task_type("reduce latency") == TaskType.OPTIMIZE

    def test_implement_keywords(self):
        assert infer_task_type("implement a new feature") == TaskType.IMPLEMENT
        assert infer_task_type("add a function to parse JSON") == TaskType.IMPLEMENT
        assert infer_task_type("create a new module") == TaskType.IMPLEMENT

    def test_workflow_keywords(self):
        assert infer_task_type("set up a workflow pipeline") == TaskType.WORKFLOW

    def test_perf_tuning_keywords(self):
        assert infer_task_type("tune the benchmark profile") == TaskType.PERF_TUNING

    def test_default_is_analyze(self):
        # No keywords match -> falls back to ANALYZE
        assert infer_task_type("hello world") == TaskType.ANALYZE

    def test_empty_string_returns_analyze(self):
        assert infer_task_type("") == TaskType.ANALYZE

    def test_none_input_does_not_raise(self):
        # The function accepts None gracefully (or ""), should not crash
        result = infer_task_type(None)  # type: ignore[arg-type]
        assert isinstance(result, TaskType)

    def test_case_insensitive(self):
        assert infer_task_type("FIX THE BUG") == TaskType.FIX
        assert infer_task_type("Optimize Performance") == TaskType.OPTIMIZE

    def test_first_match_wins_fix_beats_test(self):
        # "fix" appears before "test" in rules, so FIX wins even if both present
        assert infer_task_type("fix the failing test") == TaskType.FIX


class TestTaskTypeEnum:
    def test_all_members_exist(self):
        expected = {
            "IMPLEMENT", "FIX", "ANALYZE", "WORKFLOW", "OPTIMIZE", "PERF_TUNING"
        }
        actual = {t.name for t in TaskType}
        assert actual == expected

    def test_values_are_strings(self):
        for t in TaskType:
            assert isinstance(t.value, str)
