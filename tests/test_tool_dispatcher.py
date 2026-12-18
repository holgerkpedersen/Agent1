"""Characterization tests for agent_core.tool_dispatcher.

Covers ToolDispatcher: register, execute, available_tools, on_tool callback.
"""

from __future__ import annotations

import pytest

from agent_core.tool_dispatcher import ToolDispatcher


class TestToolDispatcher:
    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        dispatcher = ToolDispatcher()
        result = await dispatcher.execute("nonexistent", {})
        assert result == "Unknown tool: nonexistent"

    @pytest.mark.asyncio
    async def test_register_and_execute(self):
        dispatcher = ToolDispatcher()

        async def handler(args):
            return f"handled: {args.get('x')}"

        dispatcher.register("test_tool", handler)
        result = await dispatcher.execute("test_tool", {"x": 42})
        assert result == "handled: 42"

    @pytest.mark.asyncio
    async def test_available_tools_empty(self):
        dispatcher = ToolDispatcher()
        assert dispatcher.available_tools == []

    @pytest.mark.asyncio
    async def test_available_tools_lists_registered(self):
        dispatcher = ToolDispatcher()

        async def h1(args):
            return "a"

        async def h2(args):
            return "b"

        dispatcher.register("tool_a", h1)
        dispatcher.register("tool_b", h2)
        assert set(dispatcher.available_tools) == {"tool_a", "tool_b"}

    @pytest.mark.asyncio
    async def test_register_overwrites_same_name(self):
        dispatcher = ToolDispatcher()

        async def old_handler(args):
            return "old"

        async def new_handler(args):
            return "new"

        dispatcher.register("tool", old_handler)
        dispatcher.register("tool", new_handler)
        result = await dispatcher.execute("tool", {})
        assert result == "new"

    @pytest.mark.asyncio
    async def test_on_tool_called_on_success(self):
        calls = []

        def on_tool(name, elapsed, ok):
            calls.append((name, ok))

        dispatcher = ToolDispatcher(on_tool=on_tool)

        async def handler(args):
            return "ok"

        dispatcher.register("mytool", handler)
        result = await dispatcher.execute("mytool", {})
        assert result == "ok"
        assert len(calls) == 1
        assert calls[0][0] == "mytool"
        assert calls[0][1] is True

    @pytest.mark.asyncio
    async def test_on_tool_called_on_failure_and_exception_propagates(self):
        calls = []

        def on_tool(name, elapsed, ok):
            calls.append((name, ok))

        dispatcher = ToolDispatcher(on_tool=on_tool)

        async def failing_handler(args):
            raise RuntimeError("tool failed")

        dispatcher.register("bad_tool", failing_handler)
        with pytest.raises(RuntimeError, match="tool failed"):
            await dispatcher.execute("bad_tool", {})

        assert len(calls) == 1
        assert calls[0][1] is False

    @pytest.mark.asyncio
    async def test_on_tool_exception_does_not_break_execution(self):
        def bad_on_tool(name, elapsed, ok):
            raise ValueError("metrics broken")

        dispatcher = ToolDispatcher(on_tool=bad_on_tool)

        async def handler(args):
            return "still works"

        dispatcher.register("tool", handler)
        result = await dispatcher.execute("tool", {})
        assert result == "still works"

    @pytest.mark.asyncio
    async def test_no_on_tool_callback_works(self):
        dispatcher = ToolDispatcher()  # no callback

        async def handler(args):
            return "fine"

        dispatcher.register("tool", handler)
        result = await dispatcher.execute("tool", {})
        assert result == "fine"
