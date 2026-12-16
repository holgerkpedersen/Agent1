"""Characterization tests for turn_loop.py pure helper functions.

These tests document current behavior without asserting it is correct —
they are regression guards for future refactors.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock


from agent_core.turn_loop import (
    _acknowledges_failure,
    _action_request_without_evidence,
    _claims_completion,
    _is_action_request,
    _mutating_files_this_turn,
    _normal_turn_footer,
    _relative_path,
)


# ---------------------------------------------------------------------------
# _acknowledges_failure
# ---------------------------------------------------------------------------
class TestAcknowledgesFailure:
    def test_detects_error_marker(self):
        assert _acknowledges_failure("An error occurred") is True

    def test_detects_failed_marker(self):
        assert _acknowledges_failure("The test failed") is True

    def test_detects_could_not(self):
        assert _acknowledges_failure("I could not complete this") is True

    def test_detects_blocked(self):
        assert _acknowledges_failure("Blocked by permissions") is True

    def test_no_marker_returns_false(self):
        assert _acknowledges_failure("All tests passed") is False

    def test_empty_string_returns_false(self):
        assert _acknowledges_failure("") is False

    def test_none_returns_false(self):
        assert _acknowledges_failure(None) is False

    def test_case_insensitive(self):
        assert _acknowledges_failure("ERROR in log") is True


# ---------------------------------------------------------------------------
# _claims_completion
# ---------------------------------------------------------------------------
class TestClaimsCompletion:
    def test_detects_task_complete(self):
        assert _claims_completion("Task complete") is True

    def test_detects_all_done(self):
        assert _claims_completion("All done!") is True

    def test_detects_finished(self):
        assert _claims_completion("The work is finished") is True

    def test_detects_successfully(self):
        assert _claims_completion("Successfully committed") is True

    def test_no_marker_returns_false(self):
        assert _claims_completion("Still working on it") is False

    def test_empty_string_returns_false(self):
        assert _claims_completion("") is False

    def test_none_returns_false(self):
        assert _claims_completion(None) is False


# ---------------------------------------------------------------------------
# _is_action_request
# ---------------------------------------------------------------------------
class TestIsActionRequest:
    def test_detects_run_command(self):
        assert _is_action_request("run the tests") is True

    def test_detects_create_file(self):
        assert _is_action_request("create a new module") is True

    def test_detects_fix_bug(self):
        assert _is_action_request("fix the bug in parser") is True

    def test_detects_implement_feature(self):
        assert _is_action_request("implement the new API") is True

    def test_question_returns_false(self):
        assert _is_action_request("how do I run tests?") is False

    def test_empty_string_returns_false(self):
        assert _is_action_request("") is False

    def test_none_returns_false(self):
        assert _is_action_request(None) is False

    def test_no_verb_returns_false(self):
        assert _is_action_request("the weather is nice") is False


# ---------------------------------------------------------------------------
# _action_request_without_evidence
# ---------------------------------------------------------------------------
class TestActionRequestWithoutEvidence:
    def test_all_calls_failed_triggers(self):
        loop = Mock()
        loop.tool_calls_made = 3
        loop.tool_calls_failed = 3
        assert _action_request_without_evidence("run tests", loop) is True

    def test_some_calls_succeeded_no_trigger(self):
        loop = Mock()
        loop.tool_calls_made = 5
        loop.tool_calls_failed = 2
        assert _action_request_without_evidence("run tests", loop) is False

    def test_no_calls_made_no_trigger(self):
        loop = Mock()
        loop.tool_calls_made = 0
        loop.tool_calls_failed = 0
        assert _action_request_without_evidence("run tests", loop) is False

    def test_question_not_action_request(self):
        loop = Mock()
        loop.tool_calls_made = 3
        loop.tool_calls_failed = 3
        assert _action_request_without_evidence("how do I run tests?", loop) is False

    def test_missing_attributes_defaults_to_zero(self):
        loop = Mock(spec=[])
        assert _action_request_without_evidence("run tests", loop) is False


# ---------------------------------------------------------------------------
# _normal_turn_footer
# ---------------------------------------------------------------------------
class TestNormalTurnFooter:
    def test_duration_only(self):
        loop = Mock()
        loop.tool_calls_made = 0
        loop.termination_reason = "answer"
        result = _normal_turn_footer(12.5, loop, None)
        assert "12.5s" in result
        assert "✓ done" in result

    def test_steps_only(self):
        loop = Mock()
        loop.tool_calls_made = 3
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, None)
        assert "3 steps" in result

    def test_files_changed(self):
        loop = Mock()
        loop.tool_calls_made = 0
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, ["a.py", "b.py"])
        assert "2 files changed" in result

    def test_ended_early_marker(self):
        loop = Mock()
        loop.tool_calls_made = 0
        loop.termination_reason = "stuck"
        result = _normal_turn_footer(5.0, loop, None)
        assert "! ended early" in result

    def test_empty_when_nothing_to_report(self):
        loop = Mock()
        loop.tool_calls_made = 0
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, None)
        assert result == ""


# ---------------------------------------------------------------------------
# _relative_path
# ---------------------------------------------------------------------------
class TestRelativePath:
    def test_converts_to_forward_slash(self):
        agent = Mock()
        agent.workspace = str(Path("C:/Dev/Project"))
        path = "C:/Dev/Project/src/main.py"
        result = _relative_path(agent, path)
        assert "/" in result
        assert "\\" not in result

    def test_invalid_path_returns_relative_to_cwd(self):
        agent = Mock()
        agent.workspace = None
        result = _relative_path(agent, "/some/path")
        # When workspace is None, os.path.relpath uses cwd as base
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _mutating_files_this_turn
# ---------------------------------------------------------------------------
class TestMutatingFilesThisTurn:
    def test_detects_written_file(self):
        agent = Mock()
        agent._turn_start_index = 0
        agent._chat_history = [
            {
                "role": "tool",
                "content": "Written src/main.py (1234 bytes)\n[verify] py_compile ✓",
            }
        ]
        result = _mutating_files_this_turn(agent)
        assert "src/main.py" in result

    def test_detects_edited_file(self):
        agent = Mock()
        agent._turn_start_index = 0
        agent._chat_history = [
            {
                "role": "tool",
                "content": "Edited utils/helper.py (567 bytes)\n[verify] py_compile ✓",
            }
        ]
        result = _mutating_files_this_turn(agent)
        assert "utils/helper.py" in result

    def test_ignores_non_tool_messages(self):
        agent = Mock()
        agent._turn_start_index = 0
        agent._chat_history = [
            {"role": "user", "content": "[verify] py_compile\nWritten foo.py"}
        ]
        result = _mutating_files_this_turn(agent)
        assert result == []

    def test_ignores_messages_without_marker(self):
        agent = Mock()
        agent._turn_start_index = 0
        agent._chat_history = [{"role": "tool", "content": "Some other output"}]
        result = _mutating_files_this_turn(agent)
        assert result == []

    def test_respects_turn_start_index(self):
        agent = Mock()
        agent._turn_start_index = 2
        agent._chat_history = [
            {"role": "tool", "content": "Written old.py\n[verify] py_compile"},
            {"role": "user", "content": "old message"},
            {"role": "tool", "content": "Written new.py\n[verify] py_compile"},
        ]
        result = _mutating_files_this_turn(agent)
        assert "new.py" in result
        assert "old.py" not in result

    def test_deduplicates_files(self):
        agent = Mock()
        agent._turn_start_index = 0
        agent._chat_history = [
            {
                "role": "tool",
                "content": "Written same.py (100 bytes)\n[verify] py_compile",
            },
            {
                "role": "tool",
                "content": "Written same.py (200 bytes)\n[verify] py_compile",
            },
        ]
        result = _mutating_files_this_turn(agent)
        assert result.count("same.py") == 1
