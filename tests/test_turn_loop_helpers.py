"""Characterization tests for agent_core.turn_loop helper functions.

These are pure functions that process text, check markers, and compute metadata.
Testing them locks down current behaviour so refactoring can proceed safely.
"""

from __future__ import annotations

from unittest.mock import MagicMock, Mock

import pytest

from agent_core.turn_loop import (
    _acknowledges_failure,
    _claims_completion,
    _is_action_request,
    _normal_turn_footer,
    _relative_path,
    _relpath_for_display,
)


# ---------------------------------------------------------------------------
# _acknowledges_failure
# ---------------------------------------------------------------------------
class TestAcknowledgesFailure:
    """Test failure acknowledgment detection."""

    def test_detects_error_keyword(self):
        assert _acknowledges_failure("An error occurred") is True

    def test_detects_failed_keyword(self):
        assert _acknowledges_failure("The test failed") is True

    def test_detects_refused_keyword(self):
        assert _acknowledges_failure("The request was refused") is True

    def test_detects_could_not(self):
        assert _acknowledges_failure("I could not complete the task") is True

    def test_detects_unable(self):
        assert _acknowledges_failure("Unable to proceed") is True

    def test_detects_blocked(self):
        assert _acknowledges_failure("The build was blocked") is True

    def test_no_false_positive_on_success(self):
        assert _acknowledges_failure("Task completed successfully") is False

    def test_empty_string_returns_false(self):
        assert _acknowledges_failure("") is False

    def test_none_returns_false(self):
        assert _acknowledges_failure(None) is False

    def test_case_insensitive(self):
        assert _acknowledges_failure("ERROR occurred") is True
        assert _acknowledges_failure("Failed to run") is True


# ---------------------------------------------------------------------------
# _claims_completion
# ---------------------------------------------------------------------------
class TestClaimsCompletion:
    """Test completion claim detection."""

    def test_detects_task_complete(self):
        assert _claims_completion("Task complete") is True

    def test_detects_all_done(self):
        assert _claims_completion("All done!") is True

    def test_detects_finished(self):
        assert _claims_completion("The work is finished") is True

    def test_detects_completed(self):
        assert _claims_completion("Implementation completed") is True

    def test_detects_successfully(self):
        assert _claims_completion("Successfully deployed") is True

    def test_no_false_positive_on_incomplete(self):
        assert _claims_completion("Still working on it") is False

    def test_empty_string_returns_false(self):
        assert _claims_completion("") is False

    def test_none_returns_false(self):
        assert _claims_completion(None) is False

    def test_case_insensitive(self):
        assert _claims_completion("TASK COMPLETE") is True
        assert _claims_completion("All Done") is True


# ---------------------------------------------------------------------------
# _is_action_request
# ---------------------------------------------------------------------------
class TestIsActionRequest:
    """Test action request detection."""

    def test_detects_run_command(self):
        assert _is_action_request("run the tests") is True

    def test_detects_create_file(self):
        assert _is_action_request("create a new file") is True

    def test_detects_fix_bug(self):
        assert _is_action_request("fix the bug") is True

    def test_detects_implement_feature(self):
        assert _is_action_request("implement the feature") is True

    def test_detects_refactor_code(self):
        assert _is_action_request("refactor this module") is True

    def test_detects_debug_issue(self):
        assert _is_action_request("debug the problem") is True

    def test_detects_verify_work(self):
        assert _is_action_request("verify the changes") is True

    def test_detects_continue_work(self):
        assert _is_action_request("continue with the task") is True

    def test_question_mark_returns_false(self):
        assert _is_action_request("how do I run tests?") is False

    def test_empty_string_returns_false(self):
        assert _is_action_request("") is False

    def test_none_returns_false(self):
        assert _is_action_request(None) is False

    def test_pure_question_returns_false(self):
        assert _is_action_request("what is the syntax?") is False

    def test_case_insensitive(self):
        assert _is_action_request("RUN the tests") is True
        assert _is_action_request("Fix the bug") is True


# ---------------------------------------------------------------------------
# _relative_path
# ---------------------------------------------------------------------------
class TestRelativePath:
    """Test workspace-relative path computation."""

    def test_returns_relative_path(self):
        agent = MagicMock()
        agent.workspace = "C:\\Dev\\Agent1"
        result = _relative_path(agent, "C:\\Dev\\Agent1\\src\\main.py")
        assert result == "src/main.py"

    def test_handles_forward_slashes(self):
        agent = MagicMock()
        agent.workspace = "/home/user/project"
        result = _relative_path(agent, "/home/user/project/src/main.py")
        assert result == "src/main.py"

    def test_returns_relative_on_different_drive(self):
        agent = MagicMock()
        agent.workspace = "C:\\Dev\\Agent1"
        # Different drive will cause ValueError on Windows
        result = _relative_path(agent, "D:\\Other\\path.py")
        # Should return the original path or a relative path
        assert isinstance(result, str)

    def test_returns_original_on_attribute_error(self):
        agent = Mock(spec=[])  # No workspace attribute
        result = _relative_path(agent, "/some/path")
        assert result == "/some/path"


class TestRelpathForDisplay:
    """Regression: Windows paths must resolve on a POSIX host too.

    On POSIX a backslash is an ordinary filename character, so
    ``os.path.relpath`` on a Windows-style path resolved it against the CWD
    and returned ``../C:/Dev/Agent1/src/main.py`` (ubuntu-latest CI failure).
    """

    def test_windows_path_and_workspace(self):
        assert _relpath_for_display(
            "C:\\Dev\\Agent1\\src\\main.py", "C:\\Dev\\Agent1"
        ) == "src/main.py"

    def test_posix_path_and_workspace(self):
        assert _relpath_for_display(
            "/home/user/project/src/main.py", "/home/user/project"
        ) == "src/main.py"

    def test_mixed_separators(self):
        assert _relpath_for_display(
            "C:\\Dev\\Agent1\\src\\main.py", "C:/Dev/Agent1"
        ) == "src/main.py"

    def test_never_returns_backslash_or_cwd_escape(self):
        result = _relpath_for_display("C:\\Dev\\Agent1\\src\\main.py", "C:/Dev/Agent1")
        assert "\\" not in result
        assert not result.startswith("..")

    def test_path_outside_workspace_stays_relative(self):
        assert _relpath_for_display("C:\\Other\\path.py", "C:\\Dev\\Agent1") == (
            "../../Other/path.py"
        )


# ---------------------------------------------------------------------------
# _normal_turn_footer
# ---------------------------------------------------------------------------
class TestNormalTurnFooter:
    """Test turn footer generation."""

    def test_includes_duration(self):
        loop = MagicMock()
        loop.tool_calls_made = 0
        result = _normal_turn_footer(1.5, loop, [])
        assert "1.5s" in result

    def test_includes_step_count_singular(self):
        loop = MagicMock()
        loop.tool_calls_made = 1
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, [])
        assert "1 step" in result

    def test_includes_step_count_plural(self):
        loop = MagicMock()
        loop.tool_calls_made = 5
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, [])
        assert "5 steps" in result

    def test_includes_file_count_singular(self):
        loop = MagicMock()
        loop.tool_calls_made = 0
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, ["file.py"])
        assert "1 file changed" in result

    def test_includes_file_count_plural(self):
        loop = MagicMock()
        loop.tool_calls_made = 0
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, ["a.py", "b.py", "c.py"])
        assert "3 files changed" in result

    def test_shows_done_marker_on_success(self):
        loop = MagicMock()
        loop.tool_calls_made = 1
        loop.termination_reason = "answer"
        result = _normal_turn_footer(None, loop, [])
        assert "✓ done" in result

    def test_shows_ended_early_marker_on_cap(self):
        loop = MagicMock()
        loop.tool_calls_made = 10
        loop.termination_reason = "cap"
        result = _normal_turn_footer(None, loop, [])
        assert "! ended early" in result

    def test_shows_ended_early_marker_on_stuck(self):
        loop = MagicMock()
        loop.tool_calls_made = 5
        loop.termination_reason = "stuck"
        result = _normal_turn_footer(None, loop, [])
        assert "! ended early" in result

    def test_empty_when_no_metadata(self):
        loop = MagicMock()
        loop.tool_calls_made = 0
        result = _normal_turn_footer(None, loop, [])
        assert result == ""

    def test_combines_all_metadata(self):
        loop = MagicMock()
        loop.tool_calls_made = 3
        loop.termination_reason = "answer"
        result = _normal_turn_footer(2.5, loop, ["a.py", "b.py"])
        assert "2.5s" in result
        assert "3 steps" in result
        assert "2 files changed" in result
        assert "✓ done" in result


# ---------------------------------------------------------------------------
# Integration: marker constants
# ---------------------------------------------------------------------------
class TestMarkerConstants:
    """Test that marker constants are correctly defined."""

    def test_completion_markers_are_lowercase(self):
        from agent_core.turn_loop import _COMPLETION_CLAIM_MARKERS

        for marker in _COMPLETION_CLAIM_MARKERS:
            assert marker == marker.lower()

    def test_failure_markers_are_lowercase(self):
        from agent_core.turn_loop import _FAILURE_ACK_MARKERS

        for marker in _FAILURE_ACK_MARKERS:
            assert marker == marker.lower()

    def test_action_request_regex_exists(self):
        from agent_core.turn_loop import _ACTION_REQUEST_RE

        assert _ACTION_REQUEST_RE is not None
        assert hasattr(_ACTION_REQUEST_RE, "search")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
