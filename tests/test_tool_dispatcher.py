"""Characterization tests for agent_core.tool_dispatcher.

Covers ToolDispatcher: registration, execution, unknown tools, error handling,
and the on_tool callback.
"""

from __future__ import annotations

import pytest

from agent_core.tool_dispatcher import ToolDispatcher


class TestToolDispatcher:
    @pytest.fixture
    def dispatcher(self):
        return ToolDispatcher()

    @pytest.mark.asyncio
    async def test_register_and_execute(self, dispatcher):
        async def handler(args):
            return f"result:{args.get('x', 0)}"

        dispatcher.register("test_tool", handler)
        result = await dispatcher.execute("test_tool", {"x": 42})
        assert result == "result:42"

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_message(self, dispatcher):
        result = await dispatcher.execute("nonexistent", {})
        assert "Unknown tool" in result
        assert "nonexistent" in result

    @pytest.mark.asyncio
    async def test_available_tools_lists_registered(self, dispatcher):
        async def h1(args): return "a"
        async def h2(args): return "b"

        dispatcher.register("tool_a", h1)
        dispatcher.register("tool_b", h2)

        tools = dispatcher.available_tools
        assert "tool_a" in tools
        assert "tool_b" in tools
        assert len(tools) == 2

    @pytest.mark.asyncio
    async def test_handler_exception_propagates(self, dispatcher):
        async def failing_handler(args):
            raise ValueError("handler error")

        dispatcher.register("fail_tool", failing_handler)

        with pytest.raises(ValueError, match="handler error"):
            await dispatcher.execute("fail_tool", {})

    @pytest.mark.asyncio
    async def test_on_tool_callback_invoked(self):
        calls = []

        def on_tool(name, elapsed, success):
            calls.append((name, elapsed, success))

        dispatcher = ToolDispatcher(on_tool=on_tool)

        async def handler(args):
            return "ok"

        dispatcher.register("cb_tool", handler)
        await dispatcher.execute("cb_tool", {})

        assert len(calls) == 1
        name, elapsed, success = calls[0]
        assert name == "cb_tool"
        assert elapsed >= 0
        assert success is True

    @pytest.mark.asyncio
    async def test_on_tool_callback_receives_failure_flag(self):
        calls = []

        def on_tool(name, elapsed, success):
            calls.append((name, elapsed, success))

        dispatcher = ToolDispatcher(on_tool=on_tool)

        async def failing(args):
            raise RuntimeError("boom")

        dispatcher.register("fail_cb", failing)

        with pytest.raises(RuntimeError):
            await dispatcher.execute("fail_cb", {})

        assert len(calls) == 1
        _, _, success = calls[0]
        assert success is False
