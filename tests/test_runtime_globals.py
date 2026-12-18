"""Characterization tests for agent_core.runtime_globals.

Covers the live() accessor that resolves names against agent's globals at
call time (used by moved functions to see monkeypatched globals).
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock



class TestLive:
    def test_returns_default_when_name_missing(self, monkeypatch):
        # Ensure 'agent' module is not importable or has no such attr
        from agent_core.runtime_globals import live

        result = live("NONEXISTENT_NAME_XYZ", default="fallback")
        # If agent module exists but lacks the name, returns default
        assert result == "fallback"

    def test_returns_default_none_when_not_specified(self):
        from agent_core.runtime_globals import live

        result = live("ANOTHER_MISSING_NAME_QWERTY")
        assert result is None

    def test_resolves_existing_agent_attribute(self, monkeypatch):
        """If 'agent' module exists and has the attribute, live() returns it."""
        # Create a mock agent module with a known attribute
        mock_agent = MagicMock()
        mock_agent.TEST_ATTR_123 = "found_value"

        # Patch sys.modules so 'import agent' inside live() gets our mock
        monkeypatch.setitem(sys.modules, "agent", mock_agent)

        from agent_core.runtime_globals import live

        result = live("TEST_ATTR_123")
        assert result == "found_value"

    def test_returns_default_when_agent_import_fails(self, monkeypatch):
        """If importing 'agent' raises, live() returns the default."""
        # Make 'agent' unimportable by setting it to None in sys.modules
        # (Python treats None as "not found" and raises ImportError)
        monkeypatch.setitem(sys.modules, "agent", None)

        from agent_core.runtime_globals import live

        result = live("ANY_NAME", default="safe_default")
        assert result == "safe_default"
