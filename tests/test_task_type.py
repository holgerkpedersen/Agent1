"""Characterization tests for agent_core.llm.task_type.

Covers infer_task_type and the keyword rules.
"""

from __future__ import annotations


from agent_core.llm.llm_types import TaskType
from agent_core.llm.task_type import _RULES, infer_task_type


class TestInferTaskType:
    def test_fix_keywords(self):
        assert infer_task_type("fix the bug") == TaskType.FIX
        assert infer_task_type("error in code") == TaskType.FIX
        assert infer_task_type("traceback shown") == TaskType.FIX
        assert infer_task_type("regression detected") == TaskType.FIX
        assert infer_task_type("failing test") == TaskType.FIX
        assert infer_task_type("crash on startup") == TaskType.FIX

    def test_analyze_keywords_test(self):
        assert infer_task_type("run pytest") == TaskType.ANALYZE
        assert infer_task_type("test coverage") == TaskType.ANALYZE
        assert infer_task_type("check the tests") == TaskType.ANALYZE

    def test_optimize_keywords(self):
        assert infer_task_type("optimize performance") == TaskType.OPTIMIZE
        assert infer_task_type("slow query") == TaskType.OPTIMIZE
        assert infer_task_type("latency issue") == TaskType.OPTIMIZE
        assert infer_task_type("speed up the code") == TaskType.OPTIMIZE

    def test_implement_keywords(self):
        assert infer_task_type("implement feature") == TaskType.IMPLEMENT
        assert infer_task_type("add new function") == TaskType.IMPLEMENT
        assert infer_task_type("create module") == TaskType.IMPLEMENT
        assert infer_task_type("build API") == TaskType.IMPLEMENT
        assert infer_task_type("write code") == TaskType.IMPLEMENT

    def test_workflow_keywords(self):
        assert infer_task_type("workflow pipeline") == TaskType.WORKFLOW
        assert infer_task_type("chain of tasks") == TaskType.WORKFLOW

    def test_perf_tuning_keywords(self):
        assert infer_task_type("tune the parameters") == TaskType.PERF_TUNING
        assert infer_task_type("profile the code") == TaskType.PERF_TUNING
        assert infer_task_type("benchmark results") == TaskType.PERF_TUNING

    def test_analyze_keywords_general(self):
        assert infer_task_type("analyze the data") == TaskType.ANALYZE
        assert infer_task_type("investigate the issue") == TaskType.ANALYZE
        assert infer_task_type("explain this code") == TaskType.ANALYZE
        assert infer_task_type("why does this fail") == TaskType.ANALYZE
        assert infer_task_type("read the file") == TaskType.ANALYZE

    def test_default_is_analyze(self):
        # No keywords match, should default to ANALYZE
        assert infer_task_type("random text without keywords") == TaskType.ANALYZE

    def test_empty_string_returns_analyze(self):
        assert infer_task_type("") == TaskType.ANALYZE

    def test_none_input_returns_analyze(self):
        assert infer_task_type(None) == TaskType.ANALYZE  # type: ignore

    def test_case_insensitive(self):
        assert infer_task_type("FIX THE BUG") == TaskType.FIX
        assert infer_task_type("Optimize Performance") == TaskType.OPTIMIZE

    def test_fix_takes_precedence_over_other_keywords(self):
        # "fix" should win even if other keywords are present
        assert infer_task_type("fix the failing test") == TaskType.FIX
        assert infer_task_type("error in optimize code") == TaskType.FIX

    def test_mutated_files_parameter_accepted(self):
        # Parameter is accepted but doesn't change behavior (keyword rules decide)
        result = infer_task_type(
            "fix bug",
            mutated_files=["file1.py", "file2.py"],
        )
        assert result == TaskType.FIX

    def test_command_parameter_accepted(self):
        # Parameter is accepted but doesn't change behavior
        result = infer_task_type(
            "optimize code",
            command="run_cmd",
        )
        assert result == TaskType.OPTIMIZE


class TestRules:
    def test_rules_is_tuple(self):
        assert isinstance(_RULES, tuple)

    def test_rules_structure(self):
        # Each rule should be (keywords_tuple, TaskType)
        for keywords, task_type in _RULES:
            assert isinstance(keywords, tuple)
            assert all(isinstance(k, str) for k in keywords)
            assert isinstance(task_type, TaskType)

    def test_fix_rule_comes_first(self):
        # FIX should be the first rule (highest precedence)
        first_keywords, first_type = _RULES[0]
        assert first_type == TaskType.FIX
