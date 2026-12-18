"""Characterization tests for agent_core.llm.task_type.

Pins the observable contract of:
- infer_task_type function (keyword/heuristic classifier)
- _RULES ordering and keyword matching
"""

from agent_core.llm.task_type import infer_task_type, TaskType


class TestInferTaskType:
    """Characterization tests for infer_task_type function."""

    def test_fix_keywords(self):
        assert infer_task_type("fix the bug") == TaskType.FIX
        assert infer_task_type("error in code") == TaskType.FIX
        assert infer_task_type("there's a bug here") == TaskType.FIX
        assert infer_task_type("traceback shows crash") == TaskType.FIX
        assert infer_task_type("regression detected") == TaskType.FIX
        assert infer_task_type("failing test suite") == TaskType.FIX
        assert infer_task_type("application crash") == TaskType.FIX

    def test_analyze_keywords(self):
        assert infer_task_type("run the test suite") == TaskType.ANALYZE
        assert infer_task_type("pytest coverage report") == TaskType.ANALYZE
        assert infer_task_type("analyze this code") == TaskType.ANALYZE
        assert infer_task_type("investigate the issue") == TaskType.ANALYZE
        assert infer_task_type("explain how this works") == TaskType.ANALYZE
        assert infer_task_type("why does this fail") == TaskType.ANALYZE
        assert infer_task_type("read the documentation") == TaskType.ANALYZE

    def test_optimize_keywords(self):
        assert infer_task_type("optimize performance") == TaskType.OPTIMIZE
        assert infer_task_type("reduce latency") == TaskType.OPTIMIZE
        assert infer_task_type("speed up the algorithm") == TaskType.OPTIMIZE
        assert infer_task_type("performance is slow") == TaskType.OPTIMIZE

    def test_implement_keywords(self):
        assert infer_task_type("implement new feature") == TaskType.IMPLEMENT
        assert infer_task_type("add user authentication") == TaskType.IMPLEMENT
        assert infer_task_type("create a new module") == TaskType.IMPLEMENT
        assert infer_task_type("build the API") == TaskType.IMPLEMENT
        assert infer_task_type("write documentation") == TaskType.IMPLEMENT

    def test_workflow_keywords(self):
        assert infer_task_type("set up workflow") == TaskType.WORKFLOW
        # "create" matches IMPLEMENT rule first, so use a different trigger
        assert infer_task_type("pipeline orchestration") == TaskType.WORKFLOW
        assert infer_task_type("chain the steps") == TaskType.WORKFLOW

    def test_perf_tuning_keywords(self):
        assert infer_task_type("tune the parameters") == TaskType.PERF_TUNING
        assert infer_task_type("profile the code") == TaskType.PERF_TUNING
        # "performance" matches OPTIMIZE rule first, so use a different trigger
        assert infer_task_type("benchmark the results") == TaskType.PERF_TUNING

    def test_default_analyze(self):
        # No keywords matched -> default to ANALYZE
        assert infer_task_type("hello world") == TaskType.ANALYZE
        assert infer_task_type("random text") == TaskType.ANALYZE
        assert infer_task_type("") == TaskType.ANALYZE

    def test_case_insensitive(self):
        # Keywords should match regardless of case
        assert infer_task_type("FIX THE BUG") == TaskType.FIX
        assert infer_task_type("Optimize Performance") == TaskType.OPTIMIZE
        assert infer_task_type("IMPLEMENT FEATURE") == TaskType.IMPLEMENT

    def test_rule_ordering_fix_beats_others(self):
        # FIX keywords should win even if other keywords present
        assert infer_task_type("fix the failing test") == TaskType.FIX
        assert infer_task_type("error in optimize function") == TaskType.FIX

    def test_rule_ordering_test_before_analyze(self):
        # Test/coverage keywords checked before generic analyze
        assert infer_task_type("test coverage") == TaskType.ANALYZE
        assert infer_task_type("pytest analyze") == TaskType.ANALYZE

    def test_none_input(self):
        # None should be treated as empty string -> default ANALYZE
        assert infer_task_type(None) == TaskType.ANALYZE  # type: ignore

    def test_mutated_files_ignored(self):
        # mutated_files parameter is accepted but not used in current implementation
        assert (
            infer_task_type("implement feature", mutated_files=["file.py"])
            == TaskType.IMPLEMENT
        )

    def test_command_ignored(self):
        # command parameter is accepted but not used in current implementation
        assert infer_task_type("fix bug", command="/analyze") == TaskType.FIX

    def test_partial_keyword_match(self):
        # Keywords are matched as substrings, not whole words
        assert infer_task_type("prefix the data") == TaskType.FIX  # "fix" in "prefix"
        assert infer_task_type("investigate deeply") == TaskType.ANALYZE

    def test_multiple_keywords_first_match_wins(self):
        # When multiple rules match, the first rule in _RULES order wins
        # FIX comes before ANALYZE, so "fix" wins over "test"
        assert infer_task_type("fix and test") == TaskType.FIX
        # OPTIMIZE comes before IMPLEMENT
        assert infer_task_type("optimize and implement") == TaskType.OPTIMIZE

    def test_keyword_with_surrounding_text(self):
        # Keywords can appear anywhere in the text
        assert infer_task_type("please fix this issue now") == TaskType.FIX
        assert (
            infer_task_type("I need to optimize the database query")
            == TaskType.OPTIMIZE
        )
