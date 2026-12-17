"""Tests for agent_core.tool_dispatcher — ToolDispatcher registry pattern."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent_core.tool_dispatcher import ToolDispatcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_handler(result: str = "ok", delay: float = 0.0):
    """Create an async handler that returns *result* after optional *delay*."""

    async def handler(args: dict[str, Any]) -> str:
        if delay:
            await asyncio.sleep(delay)
        return result

    return handler


def _make_failing_handler(exc: Exception | None = None):
    """Create an async handler that raises an exception."""

    async def handler(args: dict[str, Any]) -> str:
        raise exc or RuntimeError("handler failed")

    return handler


# ---------------------------------------------------------------------------
# Construction & registration
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_starts_empty(self) -> None:
        d = ToolDispatcher()
        assert d.available_tools == []

    def test_register_single_tool(self) -> None:
        d = ToolDispatcher()
        d.register("read_file", _make_handler())
        assert "read_file" in d.available_tools

    def test_register_multiple_tools(self) -> None:
        d = ToolDispatcher()
        d.register("read_file", _make_handler())
        d.register("write_file", _make_handler())
        d.register("list_dir", _make_handler())
        assert set(d.available_tools) == {"read_file", "write_file", "list_dir"}

    def test_register_overwrites_existing(self) -> None:
        """Registering the same name twice replaces the handler."""
        d = ToolDispatcher()
        d.register("tool", _make_handler("first"))
        d.register("tool", _make_handler("second"))
        result = asyncio.run(d.execute("tool", {}))
        assert result == "second"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


class TestExecute:
    def test_execute_known_tool(self) -> None:
        d = ToolDispatcher()
        d.register("greet", _make_handler("hello"))
        result = asyncio.run(d.execute("greet", {}))
        assert result == "hello"

    def test_execute_unknown_tool(self) -> None:
        d = ToolDispatcher()
        result = asyncio.run(d.execute("nonexistent", {}))
        assert "Unknown tool" in result
        assert "nonexistent" in result

    def test_execute_passes_args(self) -> None:
        """Handler receives the args dict."""
        received: list[dict[str, Any]] = []

        async def handler(args: dict[str, Any]) -> str:
            received.append(args)
            return "ok"

        d = ToolDispatcher()
        d.register("tool", handler)
        asyncio.run(d.execute("tool", {"key": "value"}))
        assert received == [{"key": "value"}]

    def test_execute_handler_exception_propagates(self) -> None:
        """Exceptions from handlers are not swallowed."""
        d = ToolDispatcher()
        d.register("fail", _make_failing_handler(ValueError("boom")))
        with pytest.raises(ValueError, match="boom"):
            asyncio.run(d.execute("fail", {}))


# ---------------------------------------------------------------------------
# on_tool callback (observability)
# ---------------------------------------------------------------------------


class TestOnToolCallback:
    def test_callback_invoked_on_success(self) -> None:
        """on_tool is called with (name, elapsed, True) after success."""
        calls: list[tuple[str, float, bool]] = []

        def on_tool(name: str, elapsed: float, ok: bool) -> None:
            calls.append((name, elapsed, ok))

        d = ToolDispatcher(on_tool=on_tool)
        d.register("tool", _make_handler())
        asyncio.run(d.execute("tool", {}))

        assert len(calls) == 1
        name, elapsed, ok = calls[0]
        assert name == "tool"
        assert elapsed >= 0.0
        assert ok is True

    def test_callback_invoked_on_failure(self) -> None:
        """on_tool is called with (name, elapsed, False) after exception."""
        calls: list[tuple[str, float, bool]] = []

        def on_tool(name: str, elapsed: float, ok: bool) -> None:
            calls.append((name, elapsed, ok))

        d = ToolDispatcher(on_tool=on_tool)
        d.register("fail", _make_failing_handler())

        with pytest.raises(RuntimeError):
            asyncio.run(d.execute("fail", {}))

        assert len(calls) == 1
        name, elapsed, ok = calls[0]
        assert name == "fail"
        assert elapsed >= 0.0
        assert ok is False

    def test_callback_exception_does_not_break_execution(self) -> None:
        """If on_tool raises, the tool result is still returned."""

        def bad_callback(name: str, elapsed: float, ok: bool) -> None:
            raise ValueError("callback bug")

        d = ToolDispatcher(on_tool=bad_callback)
        d.register("tool", _make_handler("result"))
        # Should not raise — callback exception is swallowed
        result = asyncio.run(d.execute("tool", {}))
        assert result == "result"

    def test_no_callback_when_none(self) -> None:
        """No crash when on_tool is None (default)."""
        d = ToolDispatcher()
        d.register("tool", _make_handler())
        result = asyncio.run(d.execute("tool", {}))
        assert result == "ok"


# ---------------------------------------------------------------------------
# available_tools property
# ---------------------------------------------------------------------------


class TestAvailableTools:
    def test_returns_list_not_internal_dict(self) -> None:
        """available_tools returns a list, not the internal dict."""
        d = ToolDispatcher()
        d.register("a", _make_handler())
        tools = d.available_tools
        assert isinstance(tools, list)
        # Mutating the returned list doesn't affect internals
        tools.append("fake")
        assert "fake" not in d.available_tools

    def test_empty_dispatcher(self) -> None:
        d = ToolDispatcher()
        assert d.available_tools == []
