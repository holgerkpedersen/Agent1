"""Characterization tests for agent_core.llm.task_type."""

from __future__ import annotations

from agent_core.llm.task_type import infer_task_type, TaskType


class TestInferTaskTypeFix:
    def test_fix_keyword(self):
        result = infer_task_type("fix the bug")
        assert result == TaskType.FIX

    def test_error_keyword(self):
        result = infer_task_type("there is an error in the code")
        assert result == TaskType.FIX

    def test_bug_keyword(self):
        result = infer_task_type("found a bug")
        assert result == TaskType.FIX

    def test_traceback_keyword(self):
        result = infer_task_type("got a traceback")
        assert result == TaskType.FIX

    def test_regression_keyword(self):
        result = infer_task_type("this is a regression")
        assert result == TaskType.FIX

    def test_failing_keyword(self):
        result = infer_task_type("the test is failing")
        assert result == TaskType.FIX

    def test_crash_keyword(self):
        result = infer_task_type("app crash on startup")
        assert result == TaskType.FIX


class TestInferTaskTypeAnalyze:
    def test_test_keyword(self):
        result = infer_task_type("run the tests")
        assert result == TaskType.ANALYZE

    def test_pytest_keyword(self):
        result = infer_task_type("pytest failed")
        assert result == TaskType.ANALYZE

    def test_coverage_keyword(self):
        result = infer_task_type("check coverage")
        assert result == TaskType.ANALYZE

    def test_analyze_keyword(self):
        result = infer_task_type("analyze this code")
        assert result == TaskType.ANALYZE

    def test_investigate_keyword(self):
        result = infer_task_type("investigate the issue")
        assert result == TaskType.ANALYZE

    def test_explain_keyword(self):
        result = infer_task_type("explain how this works")
        assert result == TaskType.ANALYZE

    def test_why_keyword(self):
        result = infer_task_type("why is this happening")
        assert result == TaskType.ANALYZE

    def test_read_keyword(self):
        result = infer_task_type("read the documentation")
        assert result == TaskType.ANALYZE


class TestInferTaskTypeOptimize:
    def test_optimize_keyword(self):
        result = infer_task_type("optimize the algorithm")
        assert result == TaskType.OPTIMIZE

    def test_slow_keyword(self):
        result = infer_task_type("it's slow")
        assert result == TaskType.OPTIMIZE

    def test_latency_keyword(self):
        result = infer_task_type("reduce latency")
        assert result == TaskType.OPTIMIZE

    def test_speed_up_keyword(self):
        result = infer_task_type("speed up the response")
        assert result == TaskType.OPTIMIZE

    def test_performance_keyword(self):
        result = infer_task_type("performance is bad")
        assert result == TaskType.OPTIMIZE


class TestInferTaskTypeImplement:
    def test_implement_keyword(self):
        result = infer_task_type("implement a new feature")
        assert result == TaskType.IMPLEMENT

    def test_add_keyword(self):
        result = infer_task_type("add a button")
        assert result == TaskType.IMPLEMENT

    def test_create_keyword(self):
        result = infer_task_type("create a new module")
        assert result == TaskType.IMPLEMENT

    def test_feature_keyword(self):
        result = infer_task_type("add feature X")
        assert result == TaskType.IMPLEMENT

    def test_build_keyword(self):
        result = infer_task_type("build the UI")
        assert result == TaskType.IMPLEMENT

    def test_write_keyword(self):
        result = infer_task_type("write a function")
        assert result == TaskType.IMPLEMENT


class TestInferTaskTypeWorkflow:
    def test_workflow_keyword(self):
        result = infer_task_type("set up workflow")
        assert result == TaskType.WORKFLOW

    def test_pipeline_keyword(self):
        # "pipeline" alone should match WORKFLOW
        result = infer_task_type("pipeline")
        assert result == TaskType.WORKFLOW

    def test_chain_keyword(self):
        result = infer_task_type("chain the steps")
        assert result == TaskType.WORKFLOW


class TestInferTaskTypePerfTuning:
    def test_tune_keyword(self):
        result = infer_task_type("tune the parameters")
        assert result == TaskType.PERF_TUNING

    def test_profile_keyword(self):
        result = infer_task_type("profile the code")
        assert result == TaskType.PERF_TUNING

    def test_benchmark_keyword(self):
        # "benchmark" alone should match PERF_TUNING (no OPTIMIZE keywords)
        result = infer_task_type("benchmark")
        assert result == TaskType.PERF_TUNING


class TestInferTaskTypeDefault:
    def test_default_analyze(self):
        # No keywords match, should default to ANALYZE
        result = infer_task_type("hello world")
        assert result == TaskType.ANALYZE

    def test_empty_string(self):
        result = infer_task_type("")
        assert result == TaskType.ANALYZE

    def test_none_input(self):
        result = infer_task_type(None)
        assert result == TaskType.ANALYZE


class TestInferTaskTypePrecedence:
    def test_fix_beats_analyze(self):
        # "fix" should win over "test" even if both present
        result = infer_task_type("fix the failing test")
        assert result == TaskType.FIX

    def test_first_match_wins(self):
        # Rules are ordered, first match wins - "optimize" before "implement"
        result = infer_task_type("implement and optimize")
        assert result == TaskType.OPTIMIZE


class TestInferTaskTypeOptionalParams:
    def test_mutated_files_param_ignored(self):
        # mutated_files is accepted but doesn't affect keyword matching
        result = infer_task_type(
            "fix the bug",
            mutated_files=["file1.py", "file2.py"]
        )
        assert result == TaskType.FIX

    def test_command_param_ignored(self):
        # command is accepted but doesn't affect keyword matching
        result = infer_task_type(
            "analyze code",
            command="/test"
        )
        assert result == TaskType.ANALYZE
