"""Comprehensive tests for agent_core/run_utils.py pure-logic functions."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agent_core.run_utils import (
    resolve_stream_fn,
    resolve_display_mode,
    intent_mode_system_suffix,
    normal_mode_system_suffix,
    quiet_mode_system_suffix,
    final_answer_fallback,
    turn_quality_score,
    strip_dynamic_system_blocks,
    unverified_action_claim,
    _INTENT_SYSTEM_SUFFIX,
    _NORMAL_MODE_SYSTEM_SUFFIX,
    _QUIET_MODE_SYSTEM_SUFFIX,
    KNOWLEDGE_GRAPH_MARKER,
    WORKSPACE_MARKER,
    WORKSPACE_IDENTITY_MARKER,
    WORKSPACE_GRANTS_MARKER,
)


# ── System suffix functions ─────────────────────────────────────────────────


class TestIntentModeSystemSuffix:
    def test_returns_suffix_when_intent_mode(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.INTENT
            result = intent_mode_system_suffix()
            assert result == _INTENT_SYSTEM_SUFFIX
            assert "INTENT DISPLAY MODE is ON" in result

    def test_returns_empty_when_not_intent(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.VERBOSE
            result = intent_mode_system_suffix()
            assert result == ""

    def test_returns_empty_on_exception(self):
        with patch(
            "agent_core.run_utils.resolve_display_mode",
            side_effect=RuntimeError("boom"),
        ):
            result = intent_mode_system_suffix()
            assert result == ""


class TestNormalModeSystemSuffix:
    def test_returns_suffix_when_normal_mode(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.NORMAL
            result = normal_mode_system_suffix()
            assert result == _NORMAL_MODE_SYSTEM_SUFFIX
            assert "NORMAL DISPLAY MODE is ON" in result

    def test_returns_empty_when_not_normal(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.QUIET
            result = normal_mode_system_suffix()
            assert result == ""

    def test_returns_empty_on_exception(self):
        with patch(
            "agent_core.run_utils.resolve_display_mode",
            side_effect=RuntimeError("boom"),
        ):
            result = normal_mode_system_suffix()
            assert result == ""


class TestQuietModeSystemSuffix:
    def test_returns_suffix_when_quiet_mode(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.QUIET
            result = quiet_mode_system_suffix()
            assert result == _QUIET_MODE_SYSTEM_SUFFIX
            assert "QUIET DISPLAY MODE is ON" in result

    def test_returns_empty_when_not_quiet(self):
        with patch("agent_core.run_utils.resolve_display_mode") as mock_rdm:
            from agent_core.config import AgentDisplayMode

            mock_rdm.return_value = AgentDisplayMode.VERBOSE
            result = quiet_mode_system_suffix()
            assert result == ""

    def test_returns_empty_on_exception(self):
        with patch(
            "agent_core.run_utils.resolve_display_mode",
            side_effect=RuntimeError("boom"),
        ):
            result = quiet_mode_system_suffix()
            assert result == ""


# ── turn_quality_score ───────────────────────────────────────────────────────


class TestTurnQualityScore:
    def test_llm_error_returns_zero(self):
        with patch(
            "agent_core.run_utils.trace_enabled",
            return_value=False,
            create=True,
        ):
            # Patch at module level inside the function's import
            pass
        # The function imports trace_enabled from harnessfix.tracing
        # inside a try/except.
        # If that import fails, it falls through to the cheap proxy logic.
        with patch.dict(
            "sys.modules",
            {"harnessfix": MagicMock(), "harnessfix.tracing": MagicMock()},
        ):
            import sys

            mock_tracing = sys.modules["harnessfix.tracing"]
            mock_tracing.trace_enabled.return_value = False
            result = turn_quality_score("some error", [])
            assert result == 0.0

    def test_mutated_files_returns_08(self):
        with patch.dict(
            "sys.modules",
            {"harnessfix": MagicMock(), "harnessfix.tracing": MagicMock()},
        ):
            import sys

            mock_tracing = sys.modules["harnessfix.tracing"]
            mock_tracing.trace_enabled.return_value = False
            result = turn_quality_score(None, ["file1.py"])
            assert result == 0.8

    def test_clean_turn_returns_07(self):
        with patch.dict(
            "sys.modules",
            {"harnessfix": MagicMock(), "harnessfix.tracing": MagicMock()},
        ):
            import sys

            mock_tracing = sys.modules["harnessfix.tracing"]
            mock_tracing.trace_enabled.return_value = False
            result = turn_quality_score(None, [])
            assert result == 0.7

    def test_error_with_files_still_zero(self):
        with patch.dict(
            "sys.modules",
            {"harnessfix": MagicMock(), "harnessfix.tracing": MagicMock()},
        ):
            import sys

            mock_tracing = sys.modules["harnessfix.tracing"]
            mock_tracing.trace_enabled.return_value = False
            result = turn_quality_score("error occurred", ["a.py", "b.py"])
            assert result == 0.0

    def test_returns_none_on_internal_failure(self):
        # Simulate the entire try block raising an unexpected exception
        with patch.dict(
            "sys.modules",
            {"harnessfix": MagicMock(), "harnessfix.tracing": MagicMock()},
        ):
            import sys

            mock_tracing = sys.modules["harnessfix.tracing"]
            mock_tracing.trace_enabled.side_effect = RuntimeError("tracing broken")
            result = turn_quality_score(None, [])
            assert result is None


# ── strip_dynamic_system_blocks ──────────────────────────────────────────────


class TestStripDynamicSystemBlocks:
    def test_no_markers_returns_full_text(self):
        text = "You are a helpful assistant. Do good things."
        assert strip_dynamic_system_blocks(text) == text

    def test_strips_at_knowledge_graph_marker(self):
        base = "Base prompt content."
        injected = f"{base}{KNOWLEDGE_GRAPH_MARKER}\nSome graph data here"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_workspace_marker(self):
        base = "Core instructions."
        injected = f"{base}{WORKSPACE_MARKER}\n/workspace/path"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_workspace_identity_marker(self):
        base = "System prompt."
        injected = f"{base}{WORKSPACE_IDENTITY_MARKER}\nIdentity info"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_workspace_grants_marker(self):
        base = "Hello world."
        injected = f"{base}{WORKSPACE_GRANTS_MARKER}\nGrant: /allowed"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_intent_display_mode(self):
        base = "Prompt base."
        injected = f"{base}\n\nINTENT DISPLAY MODE is ON. blah blah"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_normal_display_mode(self):
        base = "Prompt base."
        injected = f"{base}\n\nNORMAL DISPLAY MODE is ON. blah"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_quiet_display_mode(self):
        base = "Prompt base."
        injected = f"{base}\n\nQUIET DISPLAY MODE is ON. blah"
        assert strip_dynamic_system_blocks(injected) == base

    def test_strips_at_language_marker(self):
        from agent_core.language import LANGUAGE_MARKER

        base = "Base text."
        injected = f"{base}{LANGUAGE_MARKER} English"
        assert strip_dynamic_system_blocks(injected) == base

    def test_multiple_markers_cuts_at_earliest(self):
        base = "Start."
        # WORKSPACE appears before KNOWLEDGE_GRAPH in the text
        injected = (
            f"{base}{WORKSPACE_MARKER}\npath\n"
            f"{KNOWLEDGE_GRAPH_MARKER}\ngraph data"
        )
        result = strip_dynamic_system_blocks(injected)
        assert result == base

    def test_empty_string(self):
        assert strip_dynamic_system_blocks("") == ""

    def test_strips_at_critical_design_constraints(self):
        base = "System core."
        injected = f"{base}\n\nCRITICAL DESIGN CONSTRAINTS\nDo not do X"
        assert strip_dynamic_system_blocks(injected) == base


# ── unverified_action_claim ──────────────────────────────────────────────────


class TestUnverifiedActionClaim:
    def test_done_with_no_tools(self):
        assert unverified_action_claim("done", 0) is True

    def test_fixed_with_no_tools(self):
        assert unverified_action_claim("I fixed it", 0) is True

    def test_all_tests_pass_with_no_tools(self):
        assert unverified_action_claim("all tests pass now", 0) is True

    def test_complete_with_no_tools(self):
        assert unverified_action_claim("complete the task", 0) is True

    def test_finished_with_no_tools(self):
        assert unverified_action_claim("finished working on it", 0) is True

    def test_done_with_tools_made_returns_false(self):
        assert unverified_action_claim("done", 3) is False

    def test_no_claim_words_returns_false(self):
        assert unverified_action_claim("hello world", 0) is False

    def test_case_insensitive(self):
        assert unverified_action_claim("DONE", 0) is True
        assert unverified_action_claim("Fixed", 0) is True

    def test_partial_word_not_matched(self):
        # "donee" should not match "done" since we split on whitespace
        assert unverified_action_claim("donee stuff", 0) is False

    def test_empty_input_returns_false(self):
        assert unverified_action_claim("", 0) is False


# ── resolve_stream_fn ────────────────────────────────────────────────────────


class TestResolveStreamFn:
    def test_explicit_bool_true_with_supported_llm(self):
        mock_llm = MagicMock()
        mock_llm._provider = "LlamaProvider"
        with patch(
            "agent_core.run_utils.provider_supports_streaming",
            return_value=True,
        ):
            result = resolve_stream_fn(True, None, llm=mock_llm)
            assert result is not None
            assert callable(result)

    def test_explicit_bool_true_with_unsupported_llm(self):
        mock_llm = MagicMock()
        mock_llm._provider = "UnknownProvider"
        with patch(
            "agent_core.run_utils.provider_supports_streaming",
            return_value=False,
        ):
            result = resolve_stream_fn(True, None, llm=mock_llm)
            assert result is None

    def test_explicit_bool_false_returns_none(self):
        mock_llm = MagicMock()
        result = resolve_stream_fn(False, None, llm=mock_llm)
        assert result is None

    def test_explicit_true_no_llm_returns_none(self):
        result = resolve_stream_fn(True, None, llm=None)
        assert result is None

    def test_legacy_convention_with_streaming_enabled(self):
        mock_llm = MagicMock()
        mock_llm._provider = "LlamaProvider"
        mock_settings = MagicMock()
        mock_settings.stream_final_answer = True

        with patch("agent_core.config.load_agent_settings", return_value=mock_settings):
            with patch(
                "agent_core.run_utils.provider_supports_streaming",
                return_value=True,
            ):
                result = resolve_stream_fn(mock_llm)
                assert result is not None
                assert callable(result)

    def test_legacy_convention_streaming_disabled(self):
        mock_llm = MagicMock()
        mock_settings = MagicMock()
        mock_settings.stream_final_answer = False

        with patch("agent_core.config.load_agent_settings", return_value=mock_settings):
            result = resolve_stream_fn(mock_llm)
            assert result is None

    def test_legacy_convention_provider_not_streaming(self):
        mock_llm = MagicMock()
        mock_llm._provider = "BadProvider"
        mock_settings = MagicMock()
        mock_settings.stream_final_answer = True

        with patch("agent_core.config.load_agent_settings", return_value=mock_settings):
            with patch(
                "agent_core.run_utils.provider_supports_streaming",
                return_value=False,
            ):
                result = resolve_stream_fn(mock_llm)
                assert result is None

    def test_legacy_convention_settings_exception(self):
        mock_llm = MagicMock()
        with patch(
            "agent_core.config.load_agent_settings",
            side_effect=RuntimeError("fail"),
        ):
            result = resolve_stream_fn(mock_llm)
            assert result is None


# ── resolve_display_mode ─────────────────────────────────────────────────────


class TestResolveDisplayMode:
    def test_returns_settings_display_mode(self):
        from agent_core.config import AgentDisplayMode

        mock_settings = MagicMock()
        mock_settings.display_mode = AgentDisplayMode.QUIET
        with patch(
            "agent_core.run_utils.load_agent_settings",
            return_value=mock_settings,
            create=True,
        ):
            # The function imports load_agent_settings inside the body
            pass
        # Patch at the import location used in the function
        with patch("agent_core.config.load_agent_settings", return_value=mock_settings):
            result = resolve_display_mode()
            assert result == AgentDisplayMode.QUIET

    def test_falls_back_to_env_on_exception(self):
        from agent_core.config import AgentDisplayMode

        with patch(
            "agent_core.config.load_agent_settings",
            side_effect=RuntimeError("nope"),
        ):
            with patch.dict("os.environ", {"AGENT_DISPLAY_MODE": "quiet"}):
                result = resolve_display_mode()
                assert result == AgentDisplayMode.QUIET

    def test_falls_back_to_verbose_when_no_env(self):
        from agent_core.config import AgentDisplayMode

        with patch(
            "agent_core.config.load_agent_settings",
            side_effect=RuntimeError("nope"),
        ):
            with patch.dict("os.environ", {}, clear=True):
                result = resolve_display_mode()
                assert result == AgentDisplayMode.VERBOSE


# ── final_answer_fallback ────────────────────────────────────────────────────


class TestFinalAnswerFallback:
    def test_none_loop_returns_no_answer(self):
        assert final_answer_fallback(None) == "(no answer produced)"

    def test_default_arg_returns_no_answer(self):
        assert final_answer_fallback() == "(no answer produced)"

    def test_zero_tool_calls_returns_no_answer(self):
        mock_loop = MagicMock()
        mock_loop.tool_calls_made = 0
        assert final_answer_fallback(mock_loop) == "(no answer produced)"

    def test_with_tool_calls_and_details(self):
        mock_loop = MagicMock()
        mock_loop.tool_calls_made = 3
        mock_loop.tools_used = {"read_file": 2, "write_file": 1}
        mock_loop.iterations_used = 5
        mock_loop.last_tool_call = "write_file"
        mock_loop.termination_reason = "max_iterations"

        result = final_answer_fallback(mock_loop)
        assert "3 tool call(s)" in result
        assert "5 iteration(s)" in result
        assert "read_filex2" in result
        assert "write_filex1" in result
        assert "Last action: write_file" in result
        assert "stopped: max_iterations" in result

    def test_with_tool_calls_no_last_or_reason(self):
        mock_loop = MagicMock()
        mock_loop.tool_calls_made = 1
        mock_loop.tools_used = {}
        mock_loop.iterations_used = 1
        mock_loop.last_tool_call = None
        mock_loop.termination_reason = None

        result = final_answer_fallback(mock_loop)
        assert "1 tool call(s)" in result
        assert "Last action" not in result
        assert "stopped" not in result

    def test_with_tools_used_none(self):
        mock_loop = MagicMock()
        mock_loop.tool_calls_made = 2
        mock_loop.tools_used = None
        mock_loop.iterations_used = 2
        mock_loop.last_tool_call = None
        mock_loop.termination_reason = None

        result = final_answer_fallback(mock_loop)
        assert "2 tool call(s)" in result
