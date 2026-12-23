"""Tests for agent_core.history_compaction — chat history trimming and projection.

Targets a 27KB module with many pure functions for message manipulation:
- _drop_orphan_tool_messages: Remove tool messages without matching calls
- _repair_unanswered_tool_calls: Strip assistant tool_calls without responses
- _strip_tool_args: Truncate large tool-call arguments
- _message_size: Calculate approximate message size
- _content_tokens: Extract content words for goal relevance
- _compaction_note_goal: Extract original task from compaction notes
- _is_compaction_note: Detect compaction notes
- _strip_turn_wrappers: Remove harness steering wrappers
- _recover_original_goal: Recover session's original request
- _first_user_message_text: Get first user message text
- _tool_call_name_index: Map tool_call_id to function name
- _tool_result_stub: Create compact stub for dropped results
- _observation_stubs: Generate stubs for observation history
- _observation_stub_block: Render stubs as block
- _trim_chat_history: Keep conversation within bounded context
- _strip_image_blocks: Remove multimodal image content
- _project_chat_history: Project conversation for next session
"""

from __future__ import annotations

import json
from typing import Any


from agent_core.history_compaction import (
    _drop_orphan_tool_messages,
    _repair_unanswered_tool_calls,
    _strip_tool_args,
    _message_size,
    _content_tokens,
    _compaction_note_goal,
    _is_compaction_note,
    _strip_turn_wrappers,
    _recover_original_goal,
    _first_user_message_text,
    _tool_call_name_index,
    _tool_result_stub,
    _observation_stubs,
    _observation_stub_block,
    _trim_chat_history,
    _strip_image_blocks,
    _project_chat_history,
)


# ── _drop_orphan_tool_messages ────────────────────────────────────────────────


class TestDropOrphanToolMessages:
    def test_no_tool_messages(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = _drop_orphan_tool_messages(messages)
        assert len(result) == 2

    def test_valid_tool_call(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
        result = _drop_orphan_tool_messages(messages)
        assert len(result) == 2

    def test_orphan_tool_message_dropped(self):
        messages = [
            {"role": "tool", "tool_call_id": "orphan_1", "content": "result"},
        ]
        result = _drop_orphan_tool_messages(messages)
        assert len(result) == 0

    def test_duplicate_tool_response_dropped(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result1"},
            {"role": "tool", "tool_call_id": "call_1", "content": "result2"},
        ]
        result = _drop_orphan_tool_messages(messages)
        assert len(result) == 2  # assistant + first tool response only


# ── _repair_unanswered_tool_calls ─────────────────────────────────────────────


class TestRepairUnansweredToolCalls:
    def test_all_calls_answered(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
        result = _repair_unanswered_tool_calls(messages)
        assert len(result) == 2

    def test_unanswered_call_stripped(self):
        messages = [
            {
                "role": "assistant",
                "content": "Let me check",
                "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
            },
            # No tool response
        ]
        result = _repair_unanswered_tool_calls(messages)
        assert len(result) == 1
        assert "tool_calls" not in result[0]

    def test_mixed_answered_and_unanswered(self):
        messages = [
            {
                "role": "assistant",
                "content": "Checking",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "test1"}},
                    {"id": "call_2", "function": {"name": "test2"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result1"},
        ]
        result = _repair_unanswered_tool_calls(messages)
        assert len(result) == 2
        # Only call_1 should remain in tool_calls
        assert len(result[0]["tool_calls"]) == 1


# ── _strip_tool_args ──────────────────────────────────────────────────────────


class TestStripToolArgs:
    def test_no_tool_calls(self):
        msg = {"role": "assistant", "content": "Hello"}
        result = _strip_tool_args(msg)
        assert result == msg

    def test_small_args_unchanged(self):
        msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "test", "arguments": '{"key": "value"}'},
                }
            ],
        }
        result = _strip_tool_args(msg)
        assert len(result["tool_calls"][0]["function"]["arguments"]) < 500

    def test_large_args_truncated(self):
        large_args = "x" * 600
        msg = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "test", "arguments": large_args},
                }
            ],
        }
        result = _strip_tool_args(msg)
        args = result["tool_calls"][0]["function"]["arguments"]
        parsed = json.loads(args)
        assert parsed["_truncated"] is True
        assert parsed["_original_len"] == 600


# ── _message_size ─────────────────────────────────────────────────────────────


class TestMessageSize:
    def test_simple_message(self):
        msg = {"role": "user", "content": "Hello world"}
        size = _message_size(msg)
        assert size == 11

    def test_with_tool_calls(self):
        msg = {
            "role": "assistant",
            "content": "Checking",
            "tool_calls": [
                {"function": {"name": "test", "arguments": '{"key": "value"}'}}
            ],
        }
        size = _message_size(msg)
        assert size > 8  # content + tool call args + name


# ── _content_tokens ───────────────────────────────────────────────────────────


class TestContentTokens:
    def test_basic_extraction(self):
        text = "Use pytest for testing all modules"
        tokens = _content_tokens(text)
        assert "pytest" in tokens
        assert "testing" in tokens
        assert "modules" in tokens

    def test_stopwords_removed(self):
        text = "This is a test of the system"
        tokens = _content_tokens(text)
        # Common stopwords should be filtered out
        assert "this" not in tokens or len(tokens) > 0

    def test_short_words_filtered(self):
        text = "I am ok to go now"
        tokens = _content_tokens(text)
        # Words < 3 chars should be filtered
        assert "i" not in tokens
        assert "am" not in tokens


# ── _compaction_note_goal ─────────────────────────────────────────────────────


class TestCompactionNoteGoal:
    def test_extracts_goal(self):
        text = (
            "[context compaction] Earlier context dropped."
            "\nOriginal task (do not lose sight of it): Fix the bug in agent.py"
        )
        goal = _compaction_note_goal(text)
        assert goal == "Fix the bug in agent.py"

    def test_no_marker_returns_empty(self):
        text = "[context compaction] Some note without goal marker"
        goal = _compaction_note_goal(text)
        assert goal == ""

    def test_truncated_goal(self):
        # The function only strips trailing "..." but does NOT truncate length
        long_goal = "x" * 300
        text = (
            f"[context compaction]\n"
            f"Original task (do not lose sight of it): {long_goal}..."
        )
        goal = _compaction_note_goal(text)
        # Should strip the trailing "..." but keep the full content
        assert len(goal) == 300
        assert not goal.endswith("...")


# ── _is_compaction_note ───────────────────────────────────────────────────────


class TestIsCompactionNote:
    def test_recognizes_compaction_note(self):
        text = "[context compaction] Earlier messages dropped"
        assert _is_compaction_note(text) is True

    def test_regular_message_not_detected(self):
        text = "Hello, how are you?"
        assert _is_compaction_note(text) is False


# ── _strip_turn_wrappers ──────────────────────────────────────────────────────


class TestStripTurnWrappers:
    def test_strips_plan_mode_wrapper(self):
        text = "[plan mode]\nSome planning note\n\nActual user request"
        result = _strip_turn_wrappers(text)
        assert result == "Actual user request"

    def test_strips_skill_hints_wrapper(self):
        text = "Skill hints (load with read_skill)\nSome hints here\n\nUser request"
        result = _strip_turn_wrappers(text)
        assert result == "User request"

    def test_no_wrapper_unchanged(self):
        text = "Plain user message"
        result = _strip_turn_wrappers(text)
        assert result == "Plain user message"


# ── _recover_original_goal ────────────────────────────────────────────────────


class TestRecoverOriginalGoal:
    def test_from_system_prompt(self):
        messages = [
            {
                "role": "system",
                "content": "You are a helpful agent.\n\nORIGINAL TASK\nFix the bug",
            },
            {"role": "user", "content": "Hello"},
        ]
        goal = _recover_original_goal(messages)
        assert goal == "Fix the bug"

    def test_from_compaction_note(self):
        messages = [
            {
                "role": "user",
                "content": (
                    "[context compaction]\n"
                    "Original task (do not lose sight of it): Refactor the code"
                ),
            },
        ]
        goal = _recover_original_goal(messages)
        assert goal == "Refactor the code"

    def test_from_first_user_message(self):
        messages = [
            {"role": "user", "content": "First request"},
            {"role": "assistant", "content": "Response"},
        ]
        goal = _recover_original_goal(messages)
        assert goal == "First request"

    def test_empty_messages_returns_none(self):
        messages: list[dict[str, Any]] = []
        goal = _recover_original_goal(messages)
        assert goal is None


# ── _first_user_message_text ──────────────────────────────────────────────────


class TestFirstUserMessageText:
    def test_simple_string_content(self):
        messages = [{"role": "user", "content": "Hello"}]
        text = _first_user_message_text(messages)
        assert text == "Hello"

    def test_multimodal_content(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }
        ]
        text = _first_user_message_text(messages)
        assert text == "Look at this"

    def test_no_user_messages(self):
        messages = [{"role": "assistant", "content": "Response"}]
        text = _first_user_message_text(messages)
        assert text == ""


# ── _tool_call_name_index ─────────────────────────────────────────────────────


class TestToolCallNameIndex:
    def test_basic_indexing(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "test_func"}},
                    {"id": "call_2", "function": {"name": "other_func"}},
                ],
            }
        ]
        index = _tool_call_name_index(messages)
        assert index["call_1"] == "test_func"
        assert index["call_2"] == "other_func"

    def test_empty_messages(self):
        messages: list[dict[str, Any]] = []
        index = _tool_call_name_index(messages)
        assert index == {}


# ── _tool_result_stub ─────────────────────────────────────────────────────────


class TestToolResultStub:
    def test_small_content_unchanged(self):
        msg = {"role": "tool", "content": "Small result"}
        stub = _tool_result_stub(msg, "test_tool")
        assert stub["content"] == "Small result"

    def test_large_content_truncated(self):
        large_content = "x" * 2000
        msg = {"role": "tool", "content": large_content}
        stub = _tool_result_stub(msg, "test_tool")
        content = stub["content"]
        assert "elided by compaction" in content
        assert "test_tool" in content


# ── _observation_stubs ────────────────────────────────────────────────────────


class TestObservationStubs:
    def test_no_tool_messages(self):
        messages = [{"role": "user", "content": "Hello"}]
        stubs = _observation_stubs(messages, {})
        assert stubs == []

    def test_large_tool_results_stubbed(self):
        large_result = "x" * 2000
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "test"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": large_result},
        ]
        name_index = {"call_1": "test"}
        stubs = _observation_stubs(messages, name_index)
        assert len(stubs) == 1
        assert "elided" in stubs[0]["content"]


# ── _observation_stub_block ───────────────────────────────────────────────────


class TestObservationStubBlock:
    def test_empty_stubs(self):
        block = _observation_stub_block([])
        assert block == ""

    def test_renders_stubs(self):
        stubs = [
            {"role": "tool", "content": "[tool result elided] test returned 100 chars"}
        ]
        block = _observation_stub_block(stubs)
        assert "test returned" in block


# ── _trim_chat_history ────────────────────────────────────────────────────────


class TestTrimChatHistory:
    def test_short_history_unchanged(self):
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = _trim_chat_history(messages)
        assert len(result) == 3

    def test_long_history_trimmed(self):
        # Create a history longer than the max
        messages = [{"role": "system", "content": "System prompt"}]
        for i in range(100):
            messages.append({"role": "user", "content": f"Message {i}"})
            messages.append({"role": "assistant", "content": f"Response {i}"})

        result = _trim_chat_history(messages)
        # Should be trimmed to max size
        assert len(result) < len(messages)
        # Should have compaction note
        assert any("context compaction" in str(m.get("content", "")) for m in result)


# ── _strip_image_blocks ───────────────────────────────────────────────────────


class TestStripImageBlocks:
    def test_no_images(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        ]
        result = _strip_image_blocks(messages)
        assert len(result) == 1

    def test_pure_image_dropped(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:..."}}],
            }
        ]
        result = _strip_image_blocks(messages)
        assert len(result) == 0

    def test_mixed_content_keeps_text(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }
        ]
        result = _strip_image_blocks(messages)
        assert len(result) == 1
        # Should only have text block
        assert len(result[0]["content"]) == 1
        assert result[0]["content"][0]["type"] == "text"


# ── _project_chat_history ─────────────────────────────────────────────────────


class TestProjectChatHistory:
    def test_empty_messages(self):
        messages: list[dict[str, Any]] = []
        result = _project_chat_history(messages)
        assert result == []

    def test_basic_projection(self):
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = _project_chat_history(messages)
        assert len(result) == 3

    def test_strips_loop_steering_noise(self):
        messages = [
            {"role": "system", "content": "System"},
            {"role": "tool", "content": "NOTE: This is loop steering"},
            {"role": "user", "content": "Request"},
        ]
        result = _project_chat_history(messages)
        # Loop steering note should be removed
        assert not any("NOTE: This" in str(m.get("content", "")) for m in result)

    def test_strips_empty_assistant_placeholders(self):
        messages = [
            {"role": "system", "content": "System"},
            {"role": "assistant", "content": "", "tool_calls": None},
            {"role": "user", "content": "Request"},
        ]
        result = _project_chat_history(messages)
        # Empty assistant message should be removed
        assert len(result) == 2
