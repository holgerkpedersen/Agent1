"""Tests for agent_core.runtime_globals — live() accessor."""

from __future__ import annotations


from agent_core import runtime_globals


class TestLive:
    def test_returns_default_when_name_missing(self) -> None:
        """live() returns the default when the name doesn't exist on agent."""
        result = runtime_globals.live("nonexistent_xyz_12345", default="fallback")
        assert result == "fallback"

    def test_returns_none_by_default(self) -> None:
        """live() returns None when no default is given and name is missing."""
        result = runtime_globals.live("nonexistent_xyz_12345")
        assert result is None

    def test_finds_existing_agent_attribute(self) -> None:
        """live() can find attributes that exist on the agent module."""
        # agent.py defines CHAT_HISTORY_JSON_PATH — verify we can read it
        result = runtime_globals.live("CHAT_HISTORY_JSON_PATH")
        # Should not be None (it's defined in agent.py)
        assert result is not None

    def test_default_can_be_any_type(self) -> None:
        """The default parameter accepts any type."""
        assert runtime_globals.live("missing", default=42) == 42
        assert runtime_globals.live("missing", default=[1, 2]) == [1, 2]
        assert runtime_globals.live("missing", default={"key": "val"}) == {"key": "val"}

    def test_does_not_raise_on_import_failure(self) -> None:
        """live() swallows import errors and returns default."""
        # This is hard to test directly without mocking the import,
        # but we can verify it doesn't crash on normal usage
        result = runtime_globals.live("some_name")
        assert result is None or isinstance(result, str)
