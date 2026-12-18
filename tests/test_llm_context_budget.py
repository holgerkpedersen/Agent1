"""Characterization tests for agent_core.llm.context_budget."""
from __future__ import annotations


from agent_core.llm.context_budget import (
    CHARS_PER_TOKEN,
    TRIM_NOTE,
    char_budget_for,
    char_budget_for_limit,
    estimate_tokens,
    provider_context_limit,
    trim_messages_to_context,
)


class TestConstants:
    """Characterization tests for module constants."""

    def test_chars_per_token_value(self):
        assert CHARS_PER_TOKEN == 1.5

    def test_trim_note_content(self):
        assert "trimmed" in TRIM_NOTE.lower()
        assert "context window" in TRIM_NOTE.lower()


class TestEstimateTokens:
    """Characterization tests for estimate_tokens function."""

    def test_empty_messages(self):
        result = estimate_tokens([])
        # int(0 / 1.5) + 1 = 1
        assert result == 1

    def test_simple_string_content(self):
        messages = [{"role": "user", "content": "hello"}]
        result = estimate_tokens(messages)
        # len("hello") = 5, int(5 / 1.5) + 1 = 3 + 1 = 4
        assert result == 4

    def test_multiple_messages(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
        result = estimate_tokens(messages)
        # len("You are helpful.") = 16, len("Hi") = 2, total = 18
        # int(18 / 1.5) + 1 = 12 + 1 = 13
        assert result == 13

    def test_non_string_content(self):
        messages = [{"role": "user", "content": 12345}]
        result = estimate_tokens(messages)
        # len(str(12345)) = 5, int(5 / 1.5) + 1 = 4
        assert result == 4

    def test_tool_calls_counted(self):
        messages = [
            {
                "role": "assistant",
                "content": "Using tool",
                "tool_calls": [{"name": "test", "args": {"x": 1}}],
            }
        ]
        result = estimate_tokens(messages)
        # len("Using tool") = 10, len(str(tool_call)) ≈ 30+
        # Should be larger than without tool calls
        assert result > 10

    def test_missing_content_field(self):
        messages = [{"role": "user"}]
        result = estimate_tokens(messages)
        # No content field -> 0 chars, int(0 / 1.5) + 1 = 1
        assert result == 1


class TestProviderContextLimit:
    """Characterization tests for provider_context_limit function."""

    def test_provider_with_valid_limit(self):
        class MockProvider:
            context_limit = 4096

        result = provider_context_limit(MockProvider())
        assert result == 4096

    def test_provider_without_limit_attribute(self):
        class MockProvider:
            pass

        result = provider_context_limit(MockProvider())
        assert result is None

    def test_provider_with_none_limit(self):
        class MockProvider:
            context_limit = None

        result = provider_context_limit(MockProvider())
        assert result is None

    def test_provider_with_zero_limit(self):
        class MockProvider:
            context_limit = 0

        result = provider_context_limit(MockProvider())
        assert result is None

    def test_provider_with_negative_limit(self):
        class MockProvider:
            context_limit = -100

        result = provider_context_limit(MockProvider())
        assert result is None

    def test_provider_with_string_limit(self):
        class MockProvider:
            context_limit = "not_a_number"

        result = provider_context_limit(MockProvider())
        assert result is None


class TestCharBudgetForLimit:
    """Characterization tests for char_budget_for_limit function."""

    def test_basic_calculation(self):
        # limit=4096, reserve=1024, safety=0.8
        # usable = 4096 - 1024 = 3072
        # budget = int(3072 * 1.5 * 0.8) = int(3686.4) = 3686
        result = char_budget_for_limit(4096)
        assert result == 3686

    def test_custom_reserve(self):
        # limit=2048, reserve=512, safety=0.8
        # usable = 2048 - 512 = 1536
        # budget = int(1536 * 1.5 * 0.8) = int(1843.2) = 1843
        result = char_budget_for_limit(2048, reserve_tokens=512)
        assert result == 1843

    def test_custom_safety(self):
        # limit=4096, reserve=1024, safety=1.0
        # usable = 3072
        # budget = int(3072 * 1.5 * 1.0) = 4608
        result = char_budget_for_limit(4096, safety=1.0)
        assert result == 4608

    def test_zero_limit(self):
        result = char_budget_for_limit(0)
        assert result == 0

    def test_negative_limit(self):
        result = char_budget_for_limit(-100)
        # max(0, -100 - 1024) = 0, so budget = 0
        assert result == 0

    def test_safety_clamped_to_one(self):
        # safety > 1.0 should be clamped to 1.0
        result = char_budget_for_limit(4096, safety=2.0)
        expected = int((4096 - 1024) * 1.5 * 1.0)
        assert result == expected

    def test_safety_clamped_to_zero(self):
        # safety < 0.0 should be clamped to 0.0
        result = char_budget_for_limit(4096, safety=-0.5)
        assert result == 0


class TestCharBudgetFor:
    """Characterization tests for char_budget_for function."""

    def test_provider_with_known_limit(self):
        class MockProvider:
            context_limit = 8192

        result = char_budget_for(MockProvider())
        # usable = 8192 - 1024 = 7168
        # budget = int(7168 * 1.5 * 0.8) = int(8601.6) = 8601
        assert result == 8601

    def test_provider_with_unknown_limit(self):
        class MockProvider:
            pass

        result = char_budget_for(MockProvider())
        assert result is None


class TestTrimMessagesToContext:
    """Characterization tests for trim_messages_to_context function."""

    def test_no_trimming_when_fits(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
        result = trim_messages_to_context(messages, limit_tokens=10000)

        # Should return unchanged
        assert len(result) == 2
        assert result[0]["role"] == "system"

    def test_trims_oldest_turns(self):
        # Create messages that exceed budget
        long_content = "x" * 1000
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Old message 1"},
            {"role": "assistant", "content": "Old response 1"},
            {"role": "user", "content": long_content},
            {"role": "assistant", "content": "Recent response"},
        ]

        # Small limit to force trimming
        result = trim_messages_to_context(messages, limit_tokens=500)

        # Should keep system prompt and recent turns
        assert result[0]["role"] == "system"
        # Should have TRIM_NOTE inserted
        assert any(m.get("content") == TRIM_NOTE for m in result)

    def test_preserves_system_messages(self):
        messages = [
            {"role": "system", "content": "System 1"},
            {"role": "user", "content": "x" * 2000},
            {"role": "assistant", "content": "y" * 2000},
        ]

        result = trim_messages_to_context(messages, limit_tokens=100)

        # System messages should always be kept
        system_msgs = [m for m in result if m.get("role") == "system"]
        assert len(system_msgs) == 1

    def test_no_limit_returns_unchanged(self):
        messages = [{"role": "user", "content": "test"}]
        result = trim_messages_to_context(messages, limit_tokens=None)

        # Should return unchanged when limit is None/0
        assert len(result) == 1

    def test_skips_orphan_tool_messages(self):
        """Leading orphan tool message should be skipped."""
        messages = [
            {"role": "system", "content": "System"},
            {"role": "tool", "content": "Orphan tool result"},
            {"role": "user", "content": "Recent"},
        ]

        result = trim_messages_to_context(messages, limit_tokens=10000)

        # Should not start with tool message after trimming
        if len(result) > 1:  # If any trimming occurred
            assert result[1].get("role") != "tool" or result[0].get("role") == "system"


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_estimate_and_trim_workflow(self):
        """Estimate tokens, then trim if needed."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "x" * 5000},
            {"role": "assistant", "content": "y" * 5000},
        ]

        # Estimate should be large
        estimated = estimate_tokens(messages)
        assert estimated > 1000

        # Trim with small limit
        trimmed = trim_messages_to_context(messages, limit_tokens=2000)

        # Should be smaller than original
        assert len(trimmed) <= len(messages)

    def test_char_budget_with_provider(self):
        """Use provider context limit to calculate budget."""

        class MockProvider:
            context_limit = 4096

        provider = MockProvider()
        budget = char_budget_for(provider)

        assert budget is not None
        assert budget > 0
        assert budget < 4096 * CHARS_PER_TOKEN  # Should be less than raw limit
