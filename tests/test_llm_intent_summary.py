"""Characterization tests for agent_core.llm.intent_summary."""

from __future__ import annotations

import pytest
from agent_core.llm.intent_summary import (
    clean_intent_reply,
    IntentSummarizer,
    MAX_INTENT_CHARS,
    MAX_COMMAND_CHARS,
)


class TestCleanIntentReply:
    def test_non_string_returns_empty(self):
        assert clean_intent_reply(None) == ""
        assert clean_intent_reply(123) == ""
        assert clean_intent_reply([]) == ""

    def test_empty_string_returns_empty(self):
        assert clean_intent_reply("") == ""
        assert clean_intent_reply("   ") == ""

    def test_error_prefix_returns_empty(self):
        assert clean_intent_reply("[Error: something went wrong]") == ""
        assert clean_intent_reply("[LM Studio error]") == ""

    def test_leaked_tool_syntax_returns_empty(self):
        assert clean_intent_reply("<|tool_call|>some call") == ""
        assert clean_intent_reply("<tool_call>test</tool_call>") == ""
        assert clean_intent_reply("assistant: I will help") == ""

    def test_strips_wrapping_quotes(self):
        result = clean_intent_reply('"Run the tests"')
        assert result == "Run the tests"

    def test_strips_leading_filler(self):
        result = clean_intent_reply("The intent is to verify the code")
        assert result == "to verify the code"

    def test_truncates_long_text(self):
        long_text = "x" * 200
        result = clean_intent_reply(long_text)
        assert len(result) <= MAX_INTENT_CHARS
        assert result.endswith("...")

    def test_rejects_command_like_output(self):
        assert clean_intent_reply("cd /home/user") == ""
        assert clean_intent_reply("python script.py") == ""
        assert clean_intent_reply("git status") == ""
        assert clean_intent_reply("pytest tests/") == ""

    def test_normal_sentence_passes_through(self):
        result = clean_intent_reply("Verify the implementation works correctly")
        assert result == "Verify the implementation works correctly"

    def test_multiline_keeps_first_line(self):
        result = clean_intent_reply("First line\nSecond paragraph\nThird")
        assert result == "First line"


class TestIntentSummarizer:
    @pytest.mark.asyncio
    async def test_empty_command_returns_empty(self):
        class FakeProvider:
            async def chat(self, messages, **kwargs):
                return "should not be called"

        summarizer = IntentSummarizer(FakeProvider())
        result = await summarizer.summarize("")
        assert result == ""

    @pytest.mark.asyncio
    async def test_successful_summarization(self):
        class FakeProvider:
            async def chat(self, messages, **kwargs):
                return "Run the test suite"

        summarizer = IntentSummarizer(FakeProvider())
        result = await summarizer.summarize("pytest tests/")
        assert result == "Run the test suite"

    @pytest.mark.asyncio
    async def test_provider_exception_returns_empty(self):
        class FailingProvider:
            async def chat(self, messages, **kwargs):
                raise RuntimeError("provider down")

        summarizer = IntentSummarizer(FailingProvider())
        result = await summarizer.summarize("some command")
        assert result == ""

    @pytest.mark.asyncio
    async def test_timeout_returns_empty(self):
        import asyncio

        class SlowProvider:
            async def chat(self, messages, **kwargs):
                await asyncio.sleep(10)
                return "too late"

        summarizer = IntentSummarizer(SlowProvider(), timeout=0.1)
        result = await summarizer.summarize("slow command")
        assert result == ""

    @pytest.mark.asyncio
    async def test_caching_works(self):
        call_count = 0

        class CountingProvider:
            async def chat(self, messages, **kwargs):
                nonlocal call_count
                call_count += 1
                return "cached result"

        summarizer = IntentSummarizer(CountingProvider())
        result1 = await summarizer.summarize("test command")
        result2 = await summarizer.summarize("test command")

        assert result1 == "cached result"
        assert result2 == "cached result"
        assert call_count == 1  # second call served from cache

    @pytest.mark.asyncio
    async def test_long_command_truncated(self):
        received_messages = []

        class CapturingProvider:
            async def chat(self, messages, **kwargs):
                received_messages.append(messages)
                return "ok"

        summarizer = IntentSummarizer(CapturingProvider())
        long_cmd = "x" * (MAX_COMMAND_CHARS + 100)
        await summarizer.summarize(long_cmd)

        # The command in the message should be truncated
        user_msg = received_messages[0][1]["content"]
        assert len(user_msg) < MAX_COMMAND_CHARS + 200  # allow for template overhead

    @pytest.mark.asyncio
    async def test_callable_interface(self):
        class FakeProvider:
            async def chat(self, messages, **kwargs):
                return "callable works"

        summarizer = IntentSummarizer(FakeProvider())
        result = await summarizer("test command")
        assert result == "callable works"
