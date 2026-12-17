"""Characterization tests for agent_core.decision_collector.

These tests document the CURRENT behavior of decision collection helpers,
including edge cases and error handling. The module is responsible for
extracting autonomous decisions from tool calls and aggregating them
for review.
"""

from datetime import datetime, timezone
from agent_core.decision_collector import (
    _parse_stamp,
    _normalise_since,
    _split_calls,
    _turn_user_input,
    _as_record,
    _discrepancy_key,
)


class TestParseStamp:
    """Characterization tests for _parse_stamp helper."""

    def test_parse_stamp_with_iso_string(self):
        result = _parse_stamp("2026-12-17T10:30:00")
        assert result is not None
        assert result.year == 2026
        assert result.month == 12
        assert result.day == 17

    def test_parse_stamp_with_z_suffix(self):
        """Z suffix is converted to +00:00."""
        result = _parse_stamp("2026-12-17T10:30:00Z")
        assert result is not None
        assert result.tzinfo is not None

    def test_parse_stamp_with_timezone(self):
        result = _parse_stamp("2026-12-17T10:30:00+05:00")
        assert result is not None
        assert result.tzinfo is not None

    def test_parse_stamp_naive_gets_utc(self):
        """Naive timestamps are assumed to be UTC."""
        result = _parse_stamp("2026-12-17T10:30:00")
        assert result is not None
        assert result.tzinfo == timezone.utc

    def test_parse_stamp_with_whitespace(self):
        """Leading/trailing whitespace is stripped."""
        result = _parse_stamp("  2026-12-17T10:30:00  ")
        assert result is not None

    def test_parse_stamp_empty_string(self):
        assert _parse_stamp("") is None

    def test_parse_stamp_whitespace_only(self):
        assert _parse_stamp("   ") is None

    def test_parse_stamp_none(self):
        assert _parse_stamp(None) is None

    def test_parse_stamp_non_string(self):
        assert _parse_stamp(123) is None
        assert _parse_stamp([]) is None
        assert _parse_stamp({}) is None

    def test_parse_stamp_invalid_format(self):
        assert _parse_stamp("not a date") is None
        assert _parse_stamp("2026-99-99") is None


class TestNormaliseSince:
    """Characterization tests for _normalise_since helper."""

    def test_normalise_since_none(self):
        assert _normalise_since(None) is None

    def test_normalise_since_aware_datetime(self):
        dt = datetime(2026, 12, 17, 10, 30, tzinfo=timezone.utc)
        result = _normalise_since(dt)
        assert result == dt

    def test_normalise_since_naive_datetime_gets_utc(self):
        dt = datetime(2026, 12, 17, 10, 30)
        result = _normalise_since(dt)
        assert result is not None
        assert result.tzinfo == timezone.utc

    def test_normalise_since_iso_string(self):
        result = _normalise_since("2026-12-17T10:30:00Z")
        assert result is not None
        assert result.year == 2026

    def test_normalise_since_invalid_string(self):
        assert _normalise_since("not a date") is None


class TestSplitCalls:
    """Characterization tests for _split_calls helper."""

    def test_split_calls_with_full_tuple(self):
        tools = [("write_file", {"path": "test.py"}, "success")]
        result = _split_calls(tools)
        assert len(result) == 1
        assert result[0] == ("write_file", {"path": "test.py"}, "success")

    def test_split_calls_with_two_element_tuple(self):
        """Two-element tuple gets empty string as result."""
        tools = [("read_file", {"path": "test.py"})]
        result = _split_calls(tools)
        assert len(result) == 1
        name, args, res = result[0]
        assert name == "read_file"
        assert args == {"path": "test.py"}
        assert res == ""

    def test_split_calls_with_list(self):
        """Lists are accepted like tuples."""
        tools = [["write_file", {"path": "test.py"}, "success"]]
        result = _split_calls(tools)
        assert len(result) == 1

    def test_split_calls_missing_args(self):
        """Missing args defaults to empty dict."""
        tools = [("write_file",)]
        result = _split_calls(tools)
        assert len(result) == 1
        name, args, res = result[0]
        assert name == "write_file"
        assert args == {}

    def test_split_calls_invalid_args_type(self):
        """Non-dict args defaults to empty dict."""
        tools = [("write_file", "not a dict", "success")]
        result = _split_calls(tools)
        assert len(result) == 1
        _, args, _ = result[0]
        assert args == {}

    def test_split_calls_none_result(self):
        """None result becomes empty string."""
        tools = [("write_file", {"path": "test.py"}, None)]
        result = _split_calls(tools)
        assert len(result) == 1
        _, _, res = result[0]
        assert res == ""

    def test_split_calls_empty_list(self):
        assert _split_calls([]) == []

    def test_split_calls_none(self):
        assert _split_calls(None) == []

    def test_split_calls_skips_invalid_entries(self):
        """Invalid entries (not tuple/list, or empty) are skipped."""
        tools = [
            ("write_file", {"path": "test.py"}, "success"),
            "invalid",  # not a tuple/list
            [],  # empty list
            (),  # empty tuple
        ]
        result = _split_calls(tools)
        assert len(result) == 1

    def test_split_calls_converts_name_to_string(self):
        """Tool name is converted to string."""
        tools = [(123, {"path": "test.py"}, "success")]
        result = _split_calls(tools)
        assert len(result) == 1
        name, _, _ = result[0]
        assert name == "123"

    def test_split_calls_none_name(self):
        """None name becomes empty string."""
        tools = [(None, {"path": "test.py"}, "success")]
        result = _split_calls(tools)
        assert len(result) == 1
        name, _, _ = result[0]
        assert name == ""


class TestTurnUserInput:
    """Characterization tests for _turn_user_input helper."""

    def test_turn_user_input_with_string_content(self):
        messages = [
            {"role": "user", "content": "write a file"},
            {"role": "assistant", "content": "I'll do that"},
        ]
        result = _turn_user_input(messages)
        assert result == "write a file"

    def test_turn_user_input_with_list_content(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "write"},
                    {"type": "text", "text": "a file"},
                ],
            }
        ]
        result = _turn_user_input(messages)
        assert result == "write a file"

    def test_turn_user_input_returns_most_recent(self):
        """Returns the most recent user message."""
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response"},
            {"role": "user", "content": "second"},
        ]
        result = _turn_user_input(messages)
        assert result == "second"

    def test_turn_user_input_skips_non_user(self):
        messages = [
            {"role": "assistant", "content": "I'll help"},
            {"role": "system", "content": "You are an agent"},
        ]
        result = _turn_user_input(messages)
        assert result == ""

    def test_turn_user_input_empty_list(self):
        assert _turn_user_input([]) == ""

    def test_turn_user_input_none(self):
        assert _turn_user_input(None) == ""

    def test_turn_user_input_invalid_message(self):
        """Non-dict messages are skipped."""
        messages = ["invalid", {"role": "user", "content": "valid"}]
        result = _turn_user_input(messages)
        assert result == "valid"

    def test_turn_user_input_missing_content(self):
        """Message without content returns empty string."""
        messages = [{"role": "user"}]
        result = _turn_user_input(messages)
        assert result == ""

    def test_turn_user_input_list_with_non_text_parts(self):
        """Non-text parts in list are ignored."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": "http://example.com"},
                    {"type": "text", "text": "valid text"},
                ],
            }
        ]
        result = _turn_user_input(messages)
        assert result == "valid text"


class TestAsRecord:
    """Characterization tests for _as_record helper."""

    def test_as_record_with_dict(self):
        record = {"type": "test", "value": 123}
        result = _as_record(record)
        assert result == record
        # Returns a copy, not the same object
        assert result is not record

    def test_as_record_with_object(self):
        """Object with attributes is converted to dict."""
        class MockDiscrepancy:
            def __init__(self):
                self.type = "test"
                self.value = 123

        obj = MockDiscrepancy()
        result = _as_record(obj)
        assert isinstance(result, dict)
        assert result["type"] == "test"
        assert result["value"] == 123


class TestDiscrepancyKey:
    """Characterization tests for _discrepancy_key helper."""

    def test_discrepancy_key_basic(self):
        record = {
            "decision_id": "dec-123",
            "discrepancy_type": "blocked_action",
            "action_tool": "write_file",
            "action_args": {"path": "test.py"},
            "suggestion": "check the decision",
        }
        key = _discrepancy_key(record)
        assert isinstance(key, tuple)
        assert len(key) == 5
        assert key[0] == "dec-123"
        assert key[1] == "blocked_action"
        assert key[2] == "write_file"

    def test_discrepancy_key_missing_fields(self):
        """Missing fields default to empty strings."""
        record = {}
        key = _discrepancy_key(record)
        assert len(key) == 5
        # All should be empty strings or their defaults
        assert key[0] == ""
        assert key[1] == ""
        assert key[2] == ""

    def test_discrepancy_key_args_serialization(self):
        """Args are serialized to JSON for stable comparison."""
        record1 = {
            "decision_id": "dec-1",
            "discrepancy_type": "test",
            "action_tool": "write",
            "action_args": {"path": "a.py", "value": 1},
            "suggestion": "",
        }
        record2 = {
            "decision_id": "dec-1",
            "discrepancy_type": "test",
            "action_tool": "write",
            "action_args": {"value": 1, "path": "a.py"},  # Same, different order
            "suggestion": "",
        }
        key1 = _discrepancy_key(record1)
        key2 = _discrepancy_key(record2)
        # Keys should be equal (args serialized with sort_keys=True)
        assert key1 == key2

    def test_discrepancy_key_different_args(self):
        """Different args produce different keys."""
        record1 = {
            "decision_id": "dec-1",
            "discrepancy_type": "test",
            "action_tool": "write",
            "action_args": {"path": "a.py"},
            "suggestion": "",
        }
        record2 = {
            "decision_id": "dec-1",
            "discrepancy_type": "test",
            "action_tool": "write",
            "action_args": {"path": "b.py"},
            "suggestion": "",
        }
        key1 = _discrepancy_key(record1)
        key2 = _discrepancy_key(record2)
        assert key1 != key2

    def test_discrepancy_key_non_serializable_args(self):
        """Non-serializable args fall back to str()."""
        record = {
            "decision_id": "dec-1",
            "discrepancy_type": "test",
            "action_tool": "write",
            "action_args": {"obj": object()},  # Not JSON serializable
            "suggestion": "",
        }
        key = _discrepancy_key(record)
        assert len(key) == 5
        # Should not raise, uses str() fallback
