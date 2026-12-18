"""Characterization tests for agent_core.suppress_log."""

from __future__ import annotations

import logging

from agent_core.suppress_log import _suppress_and_log


class TestSuppressAndLog:
    def test_no_exception_passes_through(self):
        with _suppress_and_log("test"):
            x = 1 + 1
        assert x == 2

    def test_exception_is_swallowed(self):
        # Should not raise
        with _suppress_and_log("should not crash"):
            raise ValueError("boom")
        # If we get here, the exception was suppressed

    def test_logs_warning_on_exception(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("my label"):
                raise RuntimeError("test error")

        assert "my label" in caplog.text
        assert "RuntimeError" in caplog.text

    def test_nested_suppress(self):
        # Nested suppress should work independently
        with _suppress_and_log("outer"):
            try:
                with _suppress_and_log("inner"):
                    raise KeyError("missing")
            except KeyError:
                pass  # This shouldn't happen, but just in case

    def test_return_value_from_block(self):
        # The context manager yields None; the block's return is not captured
        result = None
        with _suppress_and_log("test"):
            result = "set inside"
        assert result == "set inside"
