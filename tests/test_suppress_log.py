"""Characterization tests for agent_core.suppress_log.

Covers _suppress_and_log context manager.
"""

from __future__ import annotations

import logging


from agent_core.suppress_log import _suppress_and_log


class TestSuppressAndLog:
    def test_no_exception_passes_through(self):
        # Should not raise
        with _suppress_and_log("test label"):
            x = 1 + 1
            assert x == 2

    def test_exception_is_swallowed(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("cleanup failed"):
                raise ValueError("boom")
        # Exception should NOT propagate (we're still here)
        assert "cleanup failed" in caplog.text
        assert "ValueError" in caplog.text

    def test_logs_label_on_exception(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("my custom label"):
                raise RuntimeError("test error")
        assert "my custom label" in caplog.text

    def test_no_log_on_success(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("should not log"):
                pass  # no exception
        assert caplog.text == ""

    def test_nested_suppress(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("outer"):
                with _suppress_and_log("inner"):
                    raise KeyError("missing")
        # Inner catches it, outer never sees exception
        assert "inner" in caplog.text
        assert "KeyError" in caplog.text

    def test_traceback_included(self, caplog):
        with caplog.at_level(logging.WARNING):
            with _suppress_and_log("trace test"):
                raise TypeError("wrong type")
        # traceback.format_exc() should include the full traceback
        assert "TypeError" in caplog.text
        assert "wrong type" in caplog.text
