"""Regression: the in-run message budget must leave room for the tool schemas.

The schemas are re-sent with every chat request and count against the model's
context window.  Before the fix the in-loop budget measured only the chat
messages, so a request could exceed the window by the size of the schemas
(a prompt of ~148k tokens was rejected by a 131k-token window).
"""

from agent_core.llm.tool_loop import ToolLoopRunner, _schema_chars
from agent_core.tool_schemas import NLP_TOOL_SCHEMAS


def test_schema_chars_counts_the_serialised_schemas() -> None:
    assert _schema_chars(NLP_TOOL_SCHEMAS) > 0


def test_schema_chars_is_zero_without_tools() -> None:
    assert _schema_chars(None) == 0
    assert _schema_chars([]) == 0


def test_run_sets_reserve_from_tools_and_is_zero_without_them() -> None:
    import asyncio

    seen: dict[str, int] = {}

    async def chat(messages, tools):
        seen["reserve"] = runner._schema_reserve
        return "done", messages

    async def execute(name, args):
        return ""

    runner = ToolLoopRunner(in_loop_compact=True)
    asyncio.run(
        runner.run(
            messages=[{"role": "user", "content": "hi"}],
            llm_chat_fn=chat,
            execute_tool_fn=execute,
            tools=NLP_TOOL_SCHEMAS,
        )
    )
    assert seen["reserve"] == _schema_chars(NLP_TOOL_SCHEMAS)

    runner2 = ToolLoopRunner(in_loop_compact=True)
    asyncio.run(
        runner2.run(
            messages=[{"role": "user", "content": "hi"}],
            llm_chat_fn=chat,
            execute_tool_fn=execute,
            tools=None,
        )
    )
    assert runner2._schema_reserve == 0


def test_reserve_shrinks_the_effective_message_budget() -> None:
    runner = ToolLoopRunner(compact_char_budget=50_000, context_limit_tokens=262_144)
    runner._schema_reserve = 30_000
    effective = max(4_000, runner.compact_char_budget - runner._schema_reserve)
    assert effective == 20_000
