"""Characterization tests for agent_core.llm.context_budget."""

from __future__ import annotations

from agent_core.llm.context_budget import (
    CHARS_PER_TOKEN,
    TRIM_NOTE,
    estimate_tokens,
    provider_context_limit,
    char_budget_for_limit,
    char_budget_for,
    trim_messages_to_context,
)


class TestConstants:
    def test_chars_per_token(self):
        assert CHARS_PER_TOKEN == 1.5

    def test_trim_note(self):
        assert TRIM_NOTE == "[earlier turns trimmed to fit this model's context window]"


class TestEstimateTokens:
    def test_empty_messages(self):
        result = estimate_tokens([])
        # int(0 / 1.5) + 1 = 1
        assert result == 1

    def test_simple_message(self):
        messages = [{"content": "hello"}]
        result = estimate_tokens(messages)
        # int(5 / 1.5) + 1 = int(3.33) + 1 = 4
        assert result == 4

    def test_multiple_messages(self):
        messages = [
            {"content": "hello"},
            {"content": "world"},
        ]
        result = estimate_tokens(messages)
        # int((5 + 5) / 1.5) + 1 = int(6.67) + 1 = 7
        assert result == 7

    def test_message_with_none_content(self):
        messages = [{"content": None}]
        result = estimate_tokens(messages)
        # None is skipped, so total_chars = 0
        assert result == 1

    def test_message_with_tool_calls(self):
        messages = [
            {
                "content": "test",
                "tool_calls": [{"name": "func", "args": {}}]
            }
        ]
        result = estimate_tokens(messages)
        # Should include tool_calls in char count
        assert result > 1


class TestProviderContextLimit:
    def test_provider_with_context_limit(self):
        class MockProvider:
            context_limit = 4096

        provider = MockProvider()
        result = provider_context_limit(provider)

        assert result == 4096

    def test_provider_without_context_limit(self):
        class MockProvider:
            pass

        provider = MockProvider()
        result = provider_context_limit(provider)

        assert result is None

    def test_provider_with_zero_context_limit(self):
        class MockProvider:
            context_limit = 0

        provider = MockProvider()
        result = provider_context_limit(provider)

        # Zero should return None (not a valid limit)
        assert result is None

    def test_provider_with_negative_context_limit(self):
        class MockProvider:
            context_limit = -100

        provider = MockProvider()
        result = provider_context_limit(provider)

        # Negative should return None
        assert result is None


class TestCharBudgetForLimit:
    def test_basic_budget_calculation(self):
        # limit=4096, reserve=1024, safety=0.8
        # usable = 4096 - 1024 = 3072
        # budget = int(3072 * 1.5 * 0.8) = int(3686.4) = 3686
        result = char_budget_for_limit(4096)

        assert result == 3686

    def test_custom_reserve(self):
        # limit=4096, reserve=512, safety=0.8
        # usable = 4096 - 512 = 3584
        # budget = int(3584 * 1.5 * 0.8) = int(4300.8) = 4300
        result = char_budget_for_limit(4096, reserve_tokens=512)

        assert result == 4300

    def test_custom_safety(self):
        # limit=4096, reserve=1024, safety=1.0
        # usable = 4096 - 1024 = 3072
        # budget = int(3072 * 1.5 * 1.0) = int(4608) = 4608
        result = char_budget_for_limit(4096, safety=1.0)

        assert result == 4608

    def test_zero_limit(self):
        result = char_budget_for_limit(0)

        # usable = max(0, 0 - 1024) = 0
        # budget = int(0 * 1.5 * 0.8) = 0
        assert result == 0

    def test_limit_less_than_reserve(self):
        result = char_budget_for_limit(512, reserve_tokens=1024)

        # usable = max(0, 512 - 1024) = 0
        # budget = int(0 * 1.5 * 0.8) = 0
        assert result == 0


class TestCharBudgetFor:
    def test_provider_with_known_limit(self):
        class MockProvider:
            context_limit = 4096

        provider = MockProvider()
        result = char_budget_for(provider)

        # Should use the same calculation as char_budget_for_limit
        assert result == 3686

    def test_provider_with_unknown_limit(self):
        class MockProvider:
            pass

        provider = MockProvider()
        result = char_budget_for(provider)

        assert result is None


class TestTrimMessagesToContext:
    def test_no_trimming_when_fits(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]

        result = trim_messages_to_context(messages, limit_tokens=10000)

        # Should return unchanged when it fits
        assert len(result) == 2

    def test_trimming_drops_oldest(self):
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Old message 1"},
            {"role": "user", "content": "Old message 2"},
            {"role": "user", "content": "New message"},
        ]

        # Use a very small limit to force trimming
        result = trim_messages_to_context(messages, limit_tokens=50)

        # Should keep system and newest messages
        assert result[0]["role"] == "system"
        # Should have TRIM_NOTE inserted
        assert any(TRIM_NOTE in str(m.get("content", "")) for m in result)

    def test_no_limit_returns_unchanged(self):
        messages = [
            {"role": "user", "content": "Hello"},
        ]

        result = trim_messages_to_context(messages, limit_tokens=None)

        assert len(result) == 1

    def test_orphan_tool_message_skipped(self):
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question"},
            {"role": "tool", "content": "Tool result"},
            {"role": "assistant", "content": "Answer"},
        ]

        # Force trimming with small limit
        result = trim_messages_to_context(messages, limit_tokens=30)

        # Should not start with orphan tool message
        if len(result) > 1:  # If there's any content after system
            role = result[1].get("role")
            content = str(result[1].get("content", ""))
            assert role != "tool" or TRIM_NOTE in content
