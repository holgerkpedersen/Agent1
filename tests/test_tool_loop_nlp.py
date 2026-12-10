"""Tests for the structured NLP tool-calling loop.

The conversational agent must actually EXECUTE tool calls — never just
describe them.  These tests drive ``ToolLoopRunner`` with a scripted fake
LLM that emits native ``tool_calls`` and verify that the dispatcher runs
the tools, feeds results back, and terminates on a plain-text answer.
"""

import asyncio
import json
import os

import pytest

from agent_core.config import AgentDisplayMode
from agent_core.llm.tool_loop import ToolLoopRunner
from agent_core.tool_schemas import NLP_TOOL_NAMES, NLP_TOOL_SCHEMAS


class _ScriptedLLM:
    """A fake LLM that returns a fixed sequence of responses.

    Each entry is either a plain-text answer (loop terminates) or a
    ``(tool_name, args_dict)`` call that gets serialized to OpenAI-style
    ``tool_calls`` in the assistant message.
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def chat(self, messages, tools=None, **kwargs):
        self.calls.append((list(messages), tools))
        step = self.script.pop(0)
        if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], list):
            # Parallel tool calls: ([(name, args), ...], [(name, args), ...])
            tool_calls = []
            for i, item in enumerate(step[0]):
                if isinstance(item, tuple):
                    tool_name, args = item
                else:
                    tool_name, args = item, {}
                tool_calls.append(
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(args),
                        },
                    }
                )
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": tool_calls,
            }
            return json.dumps(message)
        if isinstance(step, tuple):
            if len(step) == 3:
                tool_name, args, narration = step
            else:
                tool_name, args = step
                narration = ""
            message = {
                "role": "assistant",
                "content": narration,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(args),
                        },
                    }
                ],
            }
            return json.dumps(message)
        return step


def _make_llm_chat_fn(fake_llm):
    """Wrap a _ScriptedLLM the same way chat_nlp wraps the real provider."""

    async def llm_chat_fn(messages, tools):
        raw = await fake_llm.chat(messages, tools)
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict) and parsed.get("tool_calls"):
            parsed.pop("role", None)
            updated = list(messages)
            updated.append(
                {"role": "assistant", "content": parsed.get("content") or "", **parsed}
            )
            return str(parsed.get("content") or ""), updated
        updated = list(messages)
        updated.append({"role": "assistant", "content": raw})
        return raw, updated

    return llm_chat_fn


class TestToolLoopExecution:
    def test_executes_tools_and_terminates_on_text(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "agent.py"}),
                ("search", {"query": "def chat_nlp"}),
                "Summary of what I found.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append((name, args))
            return f"result-of-{name}"

        runner = ToolLoopRunner(max_iterations=5)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Summary of what I found."
        assert [e[0] for e in executed] == ["read", "search"]
        # Tool results must be fed back to the LLM as role:tool messages.
        assert sum(1 for m in messages if m["role"] == "tool") == 2

    def test_stops_when_no_tool_calls(self):
        fake = _ScriptedLLM(["Just an answer, no tools."])
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(max_iterations=5)
        final_text, _ = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Just an answer, no tools."
        assert executed == []

    def test_tool_error_is_fed_back_not_crashing(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "missing.py"}),
                "I got an error.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            raise RuntimeError("boom")

        runner = ToolLoopRunner(max_iterations=5)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "I got an error."
        tool_msg = next(m for m in messages if m["role"] == "tool")
        # The tool-interface-error-detail repair feeds the exception type back
        # to the model: "Tool error (RuntimeError): boom".
        assert "Tool error (RuntimeError): boom" in tool_msg["content"]

    def test_cap_hit_while_tool_calls_pending_forces_final_synthesis(self):
        """If the model burns all iterations on tool calls, the loop must still
        produce a final text answer via a forced tool-less synthesis call."""
        fake = _ScriptedLLM(
            [
                ("list_files", {"path": "."}),
                ("list_files", {"path": "."}),
                ("list_files", {"path": "."}),
                "Final synthesis: the project has these files.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "entries"

        runner = ToolLoopRunner(max_iterations=3)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Final synthesis: the project has these files."
        # Consecutive identical calls are NOT re-executed — the first runs,
        # the two repeats get a steering note instead.
        assert executed == ["list_files"]
        # The forced call must run WITHOUT tools so a text answer is forced.
        assert fake.calls[-1][1] == []
        # The "no more tools" steering note must not leak into the history
        # that a follow-up turn would continue from.
        assert not any(
            m.get("role") == "system" and "no more tools" in str(m.get("content"))
            for m in messages
        )

    def test_consecutive_identical_calls_get_note_not_repeat_execution(self):
        """A repeated identical call must not silently re-execute; the model
        must be told it already got that result."""
        fake = _ScriptedLLM(
            [
                ("search", {"query": "_execute_nlp_tool", "path": "."}),
                ("search", {"query": "_execute_nlp_tool", "path": "."}),
                "The symbol does not exist in current code.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "only state files match"

        runner = ToolLoopRunner(max_iterations=5)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["search"]
        assert final_text == "The symbol does not exist in current code."
        notes = [m["content"] for m in messages if m["role"] == "tool"]
        assert len(notes) == 2
        assert "NOTE: This exact call has now been executed" in notes[1]

    def test_idempotent_tool_repeats_without_stuck_note(self):
        """Idempotent/read-only tools (get_current_datetime, git, etc.) should
        re-execute freely on duplicate calls without triggering the stuck-repeat
        NOTE — the result is identical by design and there is no better action."""
        fake = _ScriptedLLM(
            [
                ("get_current_datetime", {}),
                ("get_current_datetime", {}),
                ("get_current_datetime", {}),
                "The time is noted.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "2026-09-07T11:00:00"

        runner = ToolLoopRunner(max_iterations=20)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        # All three calls were executed (not blocked).
        assert executed == [
            "get_current_datetime",
            "get_current_datetime",
            "get_current_datetime",
        ]
        assert final_text == "The time is noted."
        # No stuck-repeat NOTE was injected into the tool messages.
        tool_msgs = [m["content"] for m in messages if m["role"] == "tool"]
        assert not any("NOTE: This exact call" in m for m in tool_msgs)
        assert not any("three times" in m for m in tool_msgs)

    def test_run_same_result_repeats_get_self_question_note(self):
        """Kanban 2026-11-07 (intents 87/91/93): the model re-ran the full-suite
        pytest the gate had already REFUSED, rewording the command each time so
        the exact-call duplicate guard missed it.  Three consecutive run calls
        with byte-identical output (non-run calls in between do NOT reset the
        streak) must inject the self-questioning note — every call still runs."""
        refused = "Error: full-suite pytest REFUSED - no real source file has changed"
        fake = _ScriptedLLM(
            [
                ("run", {"command": "python -m pytest -q --no-cov"}),
                ("read", {"path": "a.py"}),
                ("run", {"command": "python -m pytest -q --no-cov; echo done"}),
                ("read", {"path": "b.py"}),
                (
                    "run",
                    {"command": "python -m pytest -q --no-cov | Select-Object -Last 5"},
                ),
                "The gate refuses; using targeted lanes.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return refused if name == "run" else "content"

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["run", "read", "run", "read", "run"]
        assert final_text == "The gate refuses; using targeted lanes."
        # Steering notes are stripped from the PERSISTED history (by design),
        # so observe the injection in the prompt the NEXT LLM call receives.
        notes = [
            m["content"]
            for msgs, _tools in fake.calls
            for m in msgs
            if m["role"] == "user" and "SAME result" in str(m.get("content", ""))
        ]
        assert notes, "self-questioning note never reached the model"
        assert refused in notes[0]
        assert "Do NOT re-run the same command" in notes[0]
        # One note per completed streak: one streak of three -> exactly one.
        assert len(notes) == 1

    def test_run_different_results_get_no_same_result_note(self):
        """Legit work: run calls with DIFFERENT outputs (test runs after edits)
        must not trigger the same-result note."""
        fake = _ScriptedLLM(
            [
                ("run", {"command": "python -m pytest tests/test_a.py -q"}),
                ("run", {"command": "python -m pytest tests/test_b.py -q"}),
                ("run", {"command": "python -m pytest tests/test_c.py -q"}),
                "All lanes green.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return f"1 passed in {len(executed)}.0s"

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["run", "run", "run"]
        assert final_text == "All lanes green."
        assert not any(
            m["role"] == "user"
            and "SAME result" in str(m.get("content", ""))
            for msgs, _tools in fake.calls
            for m in msgs
        )

    def test_run_same_result_below_limit_gets_no_note(self):
        """Two identical run outputs are legit verification (run, edit-check,
        run the same lane again); only the third triggers the note."""
        same = "184 passed in 4.26s"
        cmd_a = "python -m pytest tests -q --no-cov"
        cmd_b = cmd_a + " -p no:cacheprovider"
        fake = _ScriptedLLM(
            [
                ("run", {"command": cmd_a}),
                ("run", {"command": cmd_b}),
                "Verified twice.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return same

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["run", "run"]
        assert final_text == "Verified twice."
        assert not any(
            m["role"] == "user"
            and "SAME result" in str(m.get("content", ""))
            for msgs, _tools in fake.calls
            for m in msgs
        )

    def test_non_consecutive_identical_call_still_executes(self):
        """A legit re-read (read -> edit -> read) must still work."""
        fake = _ScriptedLLM(
            [
                ("read", {"path": "f.py"}),
                ("edit", {"path": "f.py", "old_text": "a", "new_text": "b"}),
                ("read", {"path": "f.py"}),
                "Verified.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return f"result-{name}"

        runner = ToolLoopRunner(max_iterations=5)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["read", "edit", "read"]
        assert final_text == "Verified."

    def test_third_consecutive_duplicate_forces_synthesis_immediately(self):
        """A model stuck on the same call must be stopped after the third
        repeat and forced to answer — not left to burn the iteration budget.
        The scripted LLM raises IndexError if the loop asks for one more
        response after the forced call, proving early termination."""
        fake = _ScriptedLLM(
            [
                ("read", {"path": "agent.py"}),
                ("read", {"path": "agent.py"}),
                ("read", {"path": "agent.py"}),
                "I found the implementation in agent.py.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "content..."

        runner = ToolLoopRunner(max_iterations=20)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert executed == ["read"]
        assert final_text == "I found the implementation in agent.py."
        # The forced call runs without tools and only 4 LLM calls happened
        # (3 loop iterations + 1 forced synthesis) despite max_iterations=20.
        assert len(fake.calls) == 4
        assert fake.calls[-1][1] == []
        tool_msgs = [m["content"] for m in messages if m["role"] == "tool"]
        assert any("three times" in m for m in tool_msgs)

    def test_stuck_synthesis_note_does_not_leak_into_history(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("read", {"path": "a.py"}),
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(max_iterations=20)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Answer."
        assert not any(
            m.get("role") == "system"
            and "repeated the same tool call" in str(m.get("content"))
            for m in messages
        )

    def test_deadline_note_is_injected_before_cap(self):
        """A budget warning must reach the LLM before the cap hits — but must
        NOT leak into the persisted history (a fresh turn has a fresh budget)."""
        fake = _ScriptedLLM(
            [
                ("list_files", {"path": "."}),
                "Answer before the cap.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "entries"

        runner = ToolLoopRunner(max_iterations=3, deadline_window=2)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        sent_notes = [
            m["content"]
            for call in fake.calls
            for m in call[0]
            if "BUDGET WARNING" in str(m.get("content"))
        ]
        assert len(sent_notes) == 1
        assert "1 tool call" in sent_notes[0] or "tool call" in sent_notes[0]
        # The steering note must not persist into the returned history.
        assert not any("BUDGET WARNING" in str(m.get("content")) for m in messages)

    def test_no_deadline_note_when_model_answers_early(self):
        fake = _ScriptedLLM(["Just an answer, no tools."])
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(max_iterations=5, deadline_window=2)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Just an answer, no tools."
        notes = [
            m["content"]
            for m in messages
            if m["role"] == "system" and "BUDGET WARNING" in m["content"]
        ]
        assert notes == []

    def test_parallel_duplicate_reads_are_caught(self):
        """When the model emits two DIFFERENT reads in parallel, then repeats
        those same two reads on the next iteration, BOTH must be flagged as
        duplicates — not just the second one (decision #062).

        Without the per-iteration seen-set fix, only the second read would be
        caught because ``prev_call_key`` only tracks the immediately previous
        call, so read_A in batch 2 is not equal to read_B from batch 1.
        """
        fake = _ScriptedLLM(
            [
                # Iteration 1: two different reads in parallel.
                ([("read", {"path": "a.py"}), ("read", {"path": "b.py"})], []),
                # Iteration 2: same two reads repeated — both should be blocked.
                ([("read", {"path": "a.py"}), ("read", {"path": "b.py"})], []),
                "Done.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append((name, args["path"]))
            return f"content-of-{args['path']}"

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        # Only the first batch of reads should have executed.
        assert executed == [("read", "a.py"), ("read", "b.py")]
        assert final_text == "Done."
        # Both repeated calls should have gotten duplicate notes, not re-executed.
        tool_contents = [m["content"] for m in messages if m["role"] == "tool"]
        dup_notes = [c for c in tool_contents if "NOTE: This exact call" in c]
        assert len(dup_notes) == 2

    def test_stuck_batch_backfills_unanswered_tool_calls(self):
        """Regression: a mid-batch ``stuck`` break must not leave later
        tool_calls of the same assistant message without a result.

        Strict gateways reject that with HTTP 400 ("An assistant message with
        'tool_calls' must be followed by tool messages responding to each
        'tool_call_id'").  Previously the batch [repeat, write] executed only
        the repeat and silently dropped the write's result.
        """
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("read", {"path": "a.py"}),
                # Third repeat triggers `stuck`; the write follows it in the batch.
                (
                    [
                        ("read", {"path": "a.py"}),
                        ("write", {"path": "b.py", "content": "x"}),
                    ],
                    [],
                ),
                "Done.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return f"result-of-{name}"

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "Done."
        # Every assistant tool_calls message must be followed by a tool result
        # for EACH announced id (no "insufficient tool messages").
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                ids = [str(tc.get("id")) for tc in m["tool_calls"]]
                following = []
                for j in range(i + 1, len(messages)):
                    if messages[j].get("role") == "tool":
                        following.append(str(messages[j].get("tool_call_id")))
                    else:
                        break
                assert all(x in following for x in ids), (
                    f"unanswered tool_calls {ids} (following={following})"
                )

    def test_no_duplicate_tool_results_for_an_assistant_batch(self, monkeypatch):
        """Regression: the backfill must not emit a second result for an id
        already answered.  Extras are rejected by strict gateways with HTTP
        400 ("Messages with role 'tool' must be a response to a preceding
        message with 'tool_calls'")."""
        import agent_core.llm.tool_loop as tl

        monkeypatch.setattr(tl, "_TOOL_CONSECUTIVE_FAILURE_LIMIT", 2)

        fake = _ScriptedLLM(
            [
                # Batch 1: two failing calls (different args -> not duplicates).
                ([("run", {"command": "a"}), ("run", {"command": "b"})], []),
                # Batch 2: same two again -> become duplicates.
                ([("run", {"command": "a"}), ("run", {"command": "b"})], []),
                # Batch 3: first call is a 3rd consecutive repeat -> stuck break
                # before the second call runs, so the second needs a backfill.
                ([("run", {"command": "a"}), ("run", {"command": "c"})], []),
                "done",
            ]
        )

        async def execute_tool(name, args):
            return "Tool error: boom"

        runner = ToolLoopRunner(max_iterations=10)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert final_text == "done"
        # For every assistant tool_calls batch, the following tool results
        # (up to the next assistant message) must cover each announced id
        # EXACTLY once — no missing, no duplicates.
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                ids = [str(tc.get("id")) for tc in m["tool_calls"]]
                following = []
                for j in range(i + 1, len(messages)):
                    if messages[j].get("role") == "assistant":
                        break
                    if messages[j].get("role") == "tool":
                        following.append(str(messages[j].get("tool_call_id")))
                assert sorted(following) == sorted(ids), (
                    f"tool results do not match announced ids: "
                    f"announced={ids} results={following}"
                )

    def test_consecutive_failure_note_does_not_split_tool_pair(self, monkeypatch):
        """Regression: the tool consecutive-failure note must be appended
        AFTER the batch's tool results — never between an assistant
        tool_calls message and its results.

        It used to be appended inline (user role) while the tool executed, so
        the next LLM call saw ``assistant(tool_calls)`` followed by a user
        note instead of the tool result.  The gateway then rejected the turn
        with HTTP 400 "An assistant message with 'tool_calls' must be followed
        by tool messages responding to each 'tool_call_id'".
        """
        import asyncio
        import agent_core.llm.tool_loop as tl

        monkeypatch.setattr(tl, "_TOOL_CONSECUTIVE_FAILURE_LIMIT", 2)

        fake = _ScriptedLLM(
            [
                ("run", {"command": "cmd1"}),
                ("run", {"command": "cmd2"}),  # 2nd failure -> note queued
                ("run", {"command": "cmd3"}),  # next call must see a clean pair
                "done",
            ]
        )
        sent_batches = []

        async def execute_tool(name, args):
            return "Tool error: boom"

        inner = _make_llm_chat_fn(fake)

        async def capturing_fn(messages, tools):
            sent_batches.append([dict(m) for m in messages])
            return await inner(messages, tools)

        runner = ToolLoopRunner(max_iterations=10)
        final_text, _ = asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=capturing_fn,
                execute_tool_fn=execute_tool,
                tools=list(NLP_TOOL_SCHEMAS),
            )
        )

        assert final_text == "done"
        assert sent_batches, "the loop never called the LLM"
        for batch in sent_batches:
            for i, m in enumerate(batch):
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    ids = [str(tc.get("id")) for tc in m["tool_calls"]]
                    following = []
                    for j in range(i + 1, len(batch)):
                        if batch[j].get("role") == "tool":
                            following.append(str(batch[j].get("tool_call_id")))
                        else:
                            break
                    assert all(x in following for x in ids), (
                        f"tool pair split for the LLM: ids={ids} following={following}"
                    )

    def test_raised_tool_exception_counts_as_consecutive_failure(self, monkeypatch):
        """Regression: a tool that RAISES must count toward the
        consecutive-failure guard.

        The accepted ``tool-interface-error-detail`` repair changed the
        fed-back string to ``"Tool error (<ExcType>): <msg>"``, but the guard
        still matched the OLD prefix ``"Tool error:"`` — so raised exceptions
        silently stopped counting and the variant-repeat break never fired
        for them.  Exercised through the REAL code path (the tool raises).
        """
        import asyncio
        import agent_core.llm.tool_loop as tl

        monkeypatch.setattr(tl, "_TOOL_CONSECUTIVE_FAILURE_LIMIT", 2)

        fake = _ScriptedLLM(
            [
                ("run", {"command": "cmd1"}),
                ("run", {"command": "cmd2"}),  # 2nd raise -> note must be queued
                "done",
            ]
        )
        sent_batches = []

        async def execute_tool(name, args):
            raise RuntimeError("boom")

        inner = _make_llm_chat_fn(fake)

        async def capturing_fn(messages, tools):
            sent_batches.append([dict(m) for m in messages])
            return await inner(messages, tools)

        runner = ToolLoopRunner(max_iterations=10)
        final_text, _ = asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=capturing_fn,
                execute_tool_fn=execute_tool,
                tools=list(NLP_TOOL_SCHEMAS),
            )
        )

        assert final_text == "done"
        notes = [
            str(m.get("content", ""))
            for batch in sent_batches
            for m in batch
            if "no useful results" in str(m.get("content", ""))
        ]
        assert notes, (
            "a tool that raises must trigger the consecutive-failure note; "
            f"roles per batch={[[m.get('role') for m in b] for b in sent_batches]}"
        )


def _loop_runner_sync(runner, fake_llm, execute_tool, **kwargs):
    import asyncio

    return asyncio.run(
        runner.run(
            messages=[{"role": "user", "content": "do the thing"}],
            llm_chat_fn=_make_llm_chat_fn(fake_llm),
            execute_tool_fn=execute_tool,
            tools=list(NLP_TOOL_SCHEMAS),
            **kwargs,
        )
    )


class TestTraceFileEffects:
    """Self-improvement files-affected recording: tool_result/tool_error
    trace events must carry the file paths a tool call affected — and the
    effects callback must never fire when no trace sink is attached
    (decision #048: instrumentation invisible unless tracing)."""

    class _Sink:
        def __init__(self):
            self.events = []

        def emit(self, record):
            self.events.append(record)

    def test_tool_result_event_carries_affected_files(self):
        fake = _ScriptedLLM(
            [
                ("write", {"path": "a.py", "content": "x = 1\n"}),
                "Done.",
            ]
        )
        sink = self._Sink()

        async def execute_tool(name, args):
            return "written"

        runner = ToolLoopRunner(max_iterations=5, trace=sink)
        _loop_runner_sync(
            runner,
            fake,
            execute_tool,
            effects_fn=lambda name, args: ["a.py"] if name == "write" else [],
        )

        results = [e for e in sink.events if e["kind"] == "tool_result"]
        assert len(results) == 1
        assert results[0]["tool"] == "write"
        assert results[0]["affected_files"] == ["a.py"]

    def test_tool_error_event_carries_affected_files(self):
        fake = _ScriptedLLM(
            [
                ("edit", {"path": "b.py", "old_text": "x", "new_text": "y"}),
                "It failed.",
            ]
        )
        sink = self._Sink()

        async def execute_tool(name, args):
            raise RuntimeError("boom")

        runner = ToolLoopRunner(max_iterations=5, trace=sink)
        _loop_runner_sync(
            runner, fake, execute_tool, effects_fn=lambda name, args: ["b.py"]
        )

        errors = [e for e in sink.events if e["kind"] == "tool_error"]
        assert len(errors) == 1
        assert errors[0]["affected_files"] == ["b.py"]

    def test_effects_fn_never_invoked_without_trace(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "agent.py"}),
                "Done.",
            ]
        )
        invoked = []

        async def execute_tool(name, args):
            return "content"

        def effects_fn(name, args):
            invoked.append(name)
            return ["agent.py"]

        runner = ToolLoopRunner(max_iterations=5)
        final_text, _ = _loop_runner_sync(
            runner, fake, execute_tool, effects_fn=effects_fn
        )

        assert final_text == "Done."
        # Untraced runs behave byte-identically: the callback is never called.
        assert invoked == []

    def test_effects_fn_raising_never_breaks_loop(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "agent.py"}),
                "Done.",
            ]
        )
        sink = self._Sink()

        async def execute_tool(name, args):
            return "content"

        def effects_fn(name, args):
            raise RuntimeError("effects bug")

        runner = ToolLoopRunner(max_iterations=5, trace=sink)
        final_text, _ = _loop_runner_sync(
            runner, fake, execute_tool, effects_fn=effects_fn
        )

        assert final_text == "Done."
        result = [e for e in sink.events if e["kind"] == "tool_result"][0]
        assert result["affected_files"] == []


class TestNlpToolSchemas:
    def test_all_schema_names_are_valid_identifiers(self):
        for name in NLP_TOOL_NAMES:
            assert name.isidentifier(), name

    def test_every_schema_has_name_in_names_set(self):
        for schema in NLP_TOOL_SCHEMAS:
            assert schema["function"]["name"] in NLP_TOOL_NAMES


class TestAgentExecuteToolCall:
    """Drive Agent._execute_tool_call with a real temp file so the
    verification summary is produced for write/edit."""

    def test_write_verifies_python_file(self, tmp_path):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))
        target = tmp_path / "hello.py"

        async def run():
            return await agent._execute_tool_call(
                "write",
                {
                    "path": str(target),
                    "content": "def hello() -> str:\n    return 'hi'\n",
                },
            )

        result = asyncio.run(run())
        assert "Written" in result
        assert "[verify] py_compile" in result
        assert target.read_text(encoding="utf-8").startswith("def hello")

    def test_read_supports_offset_pagination(self, tmp_path):
        """read pages by LINES (1-based offset, count limit) instead of
        character offsets — char offsets kept every read landing in the same
        short region, causing repeated read loops."""
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))
        target = tmp_path / "big.py"
        target.write_text("".join(f"line{i}\n" for i in range(250)), encoding="utf-8")

        async def first_page():
            return await agent._execute_tool_call("read", {"path": str(target)})

        async def second_page():
            return await agent._execute_tool_call(
                "read",
                {"path": str(target), "offset": 101},
            )

        page1 = asyncio.run(first_page())
        assert "line0" in page1
        assert "use read with offset=101" in page1
        page2 = asyncio.run(second_page())
        assert "line100" in page2
        assert "offset=101" not in page2

    def test_read_offset_beyond_end(self, tmp_path):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))
        target = tmp_path / "small.py"
        target.write_text("abc", encoding="utf-8")

        async def run():
            return await agent._execute_tool_call(
                "read",
                {"path": str(target), "offset": 99},
            )

        assert "beyond the end" in asyncio.run(run())

    def test_edit_verifies_and_replaces_first_occurrence(self, tmp_path):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))
        target = tmp_path / "t.py"
        target.write_text("x = 1\nx = 2\n", encoding="utf-8")

        async def run():
            return await agent._execute_tool_call(
                "edit",
                {
                    "path": str(target),
                    "old_text": "x = 1",
                    "new_text": "x = 10",
                },
            )

        result = asyncio.run(run())
        assert "Edited" in result
        assert "[verify] py_compile" in result
        assert target.read_text(encoding="utf-8") == "x = 10\nx = 2\n"

    def test_unknown_tool_returns_error(self):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=".")

        async def run():
            return await agent._execute_tool_call("no_such_tool", {})

        assert "Unknown tool" in asyncio.run(run())

    @pytest.mark.skipif(
        os.name != "nt",
        reason="Git-Bash /c/... workspaces are a Windows-only concern; the "
        "test builds one by slicing a Windows path, which mangles POSIX paths",
    )
    def test_git_bash_workspace_is_normalized(self, tmp_path):
        """A Git-Bash /c/... workspace must not break subprocess-based tools
        (regression: WinError 267 'directory name is invalid' on git/run/diff).
        """
        import asyncio
        from pathlib import Path
        from agent import Agent

        repo = Path(tmp_path)
        (repo / ".git").mkdir()
        (repo / "file.txt").write_text("hello\n", encoding="utf-8")
        bash_path = "/c" + str(repo)[2:].replace("\\", "/")

        agent = Agent(workspace=bash_path)
        assert os.path.isdir(agent.workspace)
        assert agent.workspace == os.path.normpath(str(repo))

        async def run():
            return await agent._execute_tool_call("git", {"subcommand": "status"})

        result = asyncio.run(run())
        assert "Git error" not in result

    def test_git_bash_override_in_nlp_workspace_is_normalized(self, tmp_path):
        """A bad _nlp_workspace override (paste --workspace) must fall back to a
        valid cwd instead of failing subprocess tools."""
        import asyncio
        from agent import Agent

        agent = Agent(workspace=".")
        agent._nlp_workspace = "/c/definitely/not/a/dir"

        async def run():
            return await agent._execute_tool_call("git", {"subcommand": "status"})

        result = asyncio.run(run())
        assert "Git error" not in result


class TestEffectsRecordingInAgent:
    """Files-affected recording on Agent._execute_tool_call: read/write/edit
    must be reported as effects when armed — and remain a no-op when not
    (decision #048: untraced runs behave byte-identically)."""

    def test_read_is_recorded_as_effect_when_armed(self, tmp_path):
        import asyncio
        from agent import Agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        agent = Agent(workspace=str(tmp_path))
        agent._pending_effects = []

        async def run():
            await agent._execute_tool_call("read", {"path": str(target)})
            return agent._take_trace_effects("read", {})

        assert asyncio.run(run()) == [str(target)]
        # Buffer is drained: a second take returns nothing new.
        assert agent._take_trace_effects("read", {}) == []

    def test_write_and_edit_are_recorded_as_effects(self, tmp_path):
        import asyncio
        from agent import Agent

        target = tmp_path / "b.py"
        agent = Agent(workspace=str(tmp_path))
        agent._pending_effects = []

        async def write_run():
            await agent._execute_tool_call(
                "write",
                {
                    "path": str(target),
                    "content": "y = 2\n",
                },
            )
            return agent._take_trace_effects("write", {})

        assert asyncio.run(write_run()) == [str(target)]

        agent._pending_effects = []

        async def edit_run():
            await agent._execute_tool_call(
                "edit",
                {
                    "path": str(target),
                    "old_text": "y = 2",
                    "new_text": "y = 3",
                },
            )
            return agent._take_trace_effects("edit", {})

        assert asyncio.run(edit_run()) == [str(target)]

    def test_effects_list_deduplicates_paths(self, tmp_path):
        import asyncio
        from agent import Agent

        target = tmp_path / "c.py"
        target.write_text("z = 1\n", encoding="utf-8")
        agent = Agent(workspace=str(tmp_path))
        agent._pending_effects = []

        async def run():
            await agent._execute_tool_call("read", {"path": str(target)})
            await agent._execute_tool_call("read", {"path": str(target)})
            return agent._take_trace_effects("read", {})

        assert asyncio.run(run()) == [str(target)]

    def test_unarmed_agent_records_nothing(self, tmp_path):
        """Default state (no trace sink) must never record — untraced runs
        keep old behaviour, including not accumulating state."""
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))
        assert agent._pending_effects is None

        async def run():
            await agent._execute_tool_call(
                "write",
                {
                    "path": str(tmp_path / "d.py"),
                    "content": "w = 1\n",
                },
            )
            return agent._take_trace_effects("write", {})

        assert asyncio.run(run()) == []
        assert agent._pending_effects is None


class TestTraceFileEffectsChatNlp:
    """End-to-end: a traced chat_nlp run must emit tool_result events whose
    affected_files match the files the agent actually read/wrote."""

    def test_chat_nlp_trace_events_carry_affected_files(self, tmp_path):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        target = tmp_path / "hello.py"
        target.write_text("def hi():\n    pass\n", encoding="utf-8")

        class FakeLLM:
            def __init__(self):
                self.steps = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.steps += 1
                if self.steps == 1:
                    return json.dumps(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": str(target)}),
                                    },
                                }
                            ],
                        }
                    )
                return "Found it."

        class FakeTraceWriter:
            def __init__(self):
                self.events = []

            def emit(self, record):
                self.events.append(dict(record))

            def emit_task_begin(self, user_input):
                self.emit(
                    {"kind": "task_begin", "layer": "context", "user_input": user_input}
                )

            def close(self):
                pass

        writer = FakeTraceWriter()
        with (
            patch("agent.TraceWriter", lambda **kw: writer),
            patch("agent.trace_enabled", lambda: True),
        ):
            agent = Agent(workspace=str(tmp_path))
            agent.llm = FakeLLM()

            async def run():
                await agent.chat_nlp("read hello.py")

            asyncio.run(run())

        read_results = [
            e
            for e in writer.events
            if e["kind"] == "tool_result" and e.get("tool") == "read"
        ]
        assert read_results, "expected at least one read tool_result event"
        assert read_results[0]["affected_files"] == [str(target)]


class TestNoShellInjection:
    """The NLP subprocess tools must not let model-supplied text reach a shell.

    Regression: git/diff/tests built shell strings with shell=True, so an
    argument like ``--oneline && echo PWNED`` would have executed both parts.
    """

    @staticmethod
    def _echo_ran(result: str) -> bool:
        """True only if `echo PWNED` actually executed (standalone line)."""
        return any(line.strip() == "PWNED" for line in result.splitlines())

    def test_git_args_cannot_chain_shell_commands(self, tmp_path):
        import asyncio
        import subprocess
        from agent import Agent

        repo = tmp_path
        subprocess.run(["git", "init", "-q", str(repo)], check=False)
        (repo / "f.txt").write_text("x\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=False)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-qm", "init"],
            check=False,
        )
        agent = Agent(workspace=str(repo))

        async def run():
            return await agent._execute_tool_call(
                "git",
                {"subcommand": "log", "args": "--oneline && echo PWNED"},
            )

        result = asyncio.run(run())
        assert not self._echo_ran(result)

    def test_tests_path_cannot_chain_shell_commands(self, tmp_path):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=str(tmp_path))

        async def run():
            return await agent._execute_tool_call(
                "tests",
                {"path": "x; echo PWNED", "framework": "pytest"},
            )

        result = asyncio.run(run())
        assert not self._echo_ran(result)

    def test_diff_path_cannot_chain_shell_commands(self, tmp_path):
        import asyncio
        from agent import Agent

        repo = tmp_path
        (repo / "a.txt").write_text("a\n", encoding="utf-8")
        (repo / "b.txt").write_text("b\n", encoding="utf-8")
        agent = Agent(workspace=str(repo))

        async def run():
            return await agent._execute_tool_call(
                "diff",
                {"file1": 'a.txt" && echo PWNED && "'},
            )

        result = asyncio.run(run())
        assert not self._echo_ran(result)

    def test_run_tool_blocks_destructive_patterns(self):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=".")

        async def run(cmd):
            return await agent._execute_tool_call("run", {"command": cmd})

        for cmd in [
            "del /s /q C:\\x",
            "rm -rf /",
            "rmdir /s C:\\x",
            "FORMAT D:",
            "shutdown /s",
            "diskpart",
            "powershell -Command Remove-Item -Recurse C:\\x",
        ]:
            result = asyncio.run(run(cmd))
            assert "blocked" in result.lower(), cmd

    def test_run_tool_still_executes_harmless_commands(self):
        import asyncio
        from agent import Agent

        agent = Agent(workspace=".")

        async def run():
            return await agent._execute_tool_call("run", {"command": "echo hello-ok"})

        assert "hello-ok" in asyncio.run(run())


class TestRunToolShellAwareness:
    """The run tool must tell the model which shell it is on and give a hint
    when a Unix-ism like tail/grep is not available (cmd.exe on Windows)."""

    def test_detect_shell_returns_something_sensible(self):
        from agent import _detect_shell

        shell = _detect_shell()
        assert isinstance(shell, str) and shell
        lower = shell.lower()
        assert any(k in lower for k in ("bash", "cmd", "powershell", "posix"))

    def test_shell_name_consistency(self):
        """_SHELL_NAME must match _shell_name_token() (process-tree detection)."""
        from agent import _shell_name_token, _SHELL_NAME

        token = _shell_name_token()
        assert _SHELL_NAME == token
        assert token in ("cmd", "powershell", "bash")

    def test_system_prompt_contains_shell_name(self):
        """The system prompt must explicitly state SHELL_NAME so the LLM knows
        its execution environment and avoids mixing Unix/Windows commands."""
        from agent import _SYSTEM_PROMPT, _SHELL_NAME

        assert f"SHELL_NAME={_SHELL_NAME}" in _SYSTEM_PROMPT

    def test_unknown_command_gets_shell_hint(self, monkeypatch):
        import asyncio
        from agent import Agent

        # The subject is the post-execution "command not found" -> Hint path.
        # The strict run sandbox (the default) blocks an unknown binary
        # before it reaches the shell, so this test runs in dev mode.
        monkeypatch.setenv("AGENT_RUN_SANDBOX", "dev")
        agent = Agent(workspace=".")

        async def run():
            return await agent._execute_tool_call(
                # A name guaranteed to be absent on every platform/PATH: the
                # subject is the "command not found" -> Hint path, which must
                # not depend on whether real Unix tools like tail exist.
                "run",
                {"command": "definitely_not_a_real_command_9k2f"},
            )

        result = asyncio.run(run())
        assert "Hint" in result
        # `grep` is the tool BOTH hint variants name (cmd.exe: "tail/grep/ls",
        # POSIX: "ls/cat/grep/find") — `tail` only appears on Windows.
        assert "grep" in result

    def test_silent_pipeline_failure_gets_shell_hint(self, monkeypatch):
        """cmd.exe fails whole Unix-style pipelines silently (rc 255, no
        output) when a pipe element does not exist.  Both sides use names
        guaranteed to be absent everywhere — real tools (mypy/tail) exist on
        CI runners, which made the pipeline actually run and hid the bug."""
        import os
        import asyncio
        from agent import Agent

        # Post-execution shell-awareness path: the strict sandbox (default)
        # would block the unknown binaries before they reach the shell.
        monkeypatch.setenv("AGENT_RUN_SANDBOX", "dev")
        agent = Agent(workspace=".")

        async def run():
            return await agent._execute_tool_call(
                "run",
                {
                    "command": (
                        "definitely_not_a_real_cmd_9k2f x "
                        "2>&1 | definitely_not_a_real_cmd2_9k2f -40"
                    )
                },
            )

        result = asyncio.run(run())
        if os.name == "nt":
            assert "Hint" in result
            assert "python -m" in result
        else:
            assert result  # on POSIX the pipeline simply produces output/errors


class TestPersistentChatHistory:
    """The NLP conversation must survive REPL restarts via chat_history.json."""

    def test_loads_history_from_previous_session(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"

        class NarrationLLM:
            def __init__(self):
                self.calls = 0
        history_file.write_text(
            json.dumps(
                [
                    {"role": "user", "content": "Analyze the project"},
                    {"role": "assistant", "content": "Jeg fandt 5 ting."},
                ]
            ),
            encoding="utf-8",
        )
        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            assert len(agent._chat_history) == 2
            assert agent._chat_history[0]["content"] == "Analyze the project"

    def test_corrupt_history_file_falls_back_to_empty(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"
        history_file.write_text("{not valid json", encoding="utf-8")
        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            assert agent._chat_history == []

    def test_saves_history_after_nlp_turn(self, tmp_path):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"

        class FakeLLM:
            async def chat(self, messages, tools=None, **kwargs):
                return "Summary of the analysis."

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            agent.llm = FakeLLM()

            async def run():
                await agent.chat_nlp("Analyze the project")

            asyncio.run(run())

            assert history_file.exists()
            saved = json.loads(history_file.read_text(encoding="utf-8"))
            roles = [m["role"] for m in saved]
            assert roles == ["system", "user", "assistant"]
            assert saved[1]["content"] == "Analyze the project"
            assert saved[2]["content"] == "Summary of the analysis."

    def test_trim_keeps_system_prompt_and_tail(self, tmp_path):
        import asyncio
        from unittest.mock import patch
        from agent import Agent, _trim_chat_history

        history_file = tmp_path / "chat_history.json"
        messages = [{"role": "system", "content": "SYS"}]
        messages += [{"role": "user", "content": f"msg-{i}"} for i in range(80)]

        trimmed = _trim_chat_history(messages)
        assert len(trimmed) == 60
        assert trimmed[0]["content"] == "SYS"
        assert trimmed[-1]["content"] == "msg-79"
        # The count-cap trim now leaves a compaction NOTE as the first body
        # slot instead of dropping the oldest messages silently (the note
        # repeats the pinned "Original task" so the agent cannot forget it —
        # see tests/test_original_goal.py).  The note takes one slot, so the
        # kept tail is one message shorter than the old silent-drop contract.
        assert trimmed[1]["content"].startswith("[context compaction]")

        class FakeLLM:
            async def chat(self, messages, tools=None, **kwargs):
                return "done"

        # Redirect BOTH persisted-state files to tmp_path: chat_nlp persists
        # agent memory too (_save_memory in _finish_turn), and a real
        # agent_memory.json whose files_read contains a decision-referenced
        # path would make _refresh_system_message append the constraints block
        # to "SYS", breaking the exact-content assertions below (see
        # test_quickwins_2026_08_25.py for the same isolation rule).
        # The agent also runs in an ISOLATED WORKSPACE (tmp_path), not ".":
        # _refresh_system_message rebuilds its dynamic blocks FROM THE
        # WORKSPACE, and the skill index (agent_core.skills) is workspace-
        # derived.  Vendoring runbooks into skills/ therefore made
        # Agent(workspace=".") append the index to "SYS" and broke the
        # exact-content assertions below -- which are about trimming, not
        # about dynamic blocks.  An empty workspace keeps them exact; the
        # skills-in-prompt contract is covered by test_vendored_skills.py.
        memory_file = tmp_path / "agent_memory.json"
        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(memory_file)),
        ):
            agent = Agent(workspace=str(tmp_path))
            agent._chat_history = list(messages)
            agent.llm = FakeLLM()

            async def run():
                await agent.chat_nlp("hello")

            asyncio.run(run())
            # The SAVED history is the projected bounded window: system prompt
            # plus the compaction note (first body slot) and the newest 58
            # messages (msg-24..msg-79, hello, done).
            saved = json.loads(history_file.read_text(encoding="utf-8"))
            assert len(saved) == 60
            # The system message is the base prompt PLUS workspace-derived
            # dynamic blocks (the skill index — ``Agent(workspace=".")`` scans
            # the repo's skills/).  Assert the base survives, not byte-equality.
            assert saved[0]["content"].startswith("SYS")
            assert saved[1]["content"].startswith("[context compaction]")
            assert saved[2]["content"] == "msg-24"
            assert saved[-2]["content"] == "hello"
            assert saved[-1]["content"] == "done"

    def test_projection_keeps_bounded_multi_exchange(self):
        from agent import _project_chat_history

        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "old task"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "new task"},
            {"role": "assistant", "content": "new answer"},
        ]
        projected = _project_chat_history(messages)
        # Multi-exchange history survives the projection (bounded only by
        # _trim_chat_history), so a fresh session continues the dialogue.
        assert [m["content"] for m in projected] == [
            "SYS",
            "old task",
            "old answer",
            "new task",
            "new answer",
        ]

    def test_projection_drops_steering_notes_and_empty_placeholders(self):
        from agent import _project_chat_history

        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "resultat"},
            {
                "role": "tool",
                "tool_call_id": "t2",
                "content": "NOTE: This exact call was just executed ...",
            },
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "final answer"},
        ]
        projected = _project_chat_history(messages)
        assert [m["content"] for m in projected if m["content"]] == [
            "SYS",
            "task",
            "resultat",
            "final answer",
        ]
        # The empty assistant WITH tool_calls stays (it pairs with the result)…
        tool_calls = [m for m in projected if m.get("tool_calls")]
        assert len(tool_calls) == 1

    def test_orphan_tool_messages_dropped(self):
        """A tool message without a matching assistant tool_calls message is
        an orphan — strict gateways (opencode Console Go) reject those with
        HTTP 400, so they must never reach the payload."""
        from agent import _drop_orphan_tool_messages

        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "a"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "res"},
            {"role": "user", "content": "b"},
            {
                "role": "tool",
                "tool_call_id": "ghost-1",
                "content": "no matching assistant",
            },
        ]
        cleaned = _drop_orphan_tool_messages(messages)
        assert [m["role"] for m in cleaned] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert [m.get("tool_call_id") for m in cleaned if m.get("role") == "tool"] == [
            "c1"
        ]

    def test_projection_repairs_unanswered_tool_calls(self):
        """Regression (2026-09-21): the projection drops loop-steering results
        ("NOTE: This ...") as cross-session noise, which orphaned the assistant
        ``tool_calls`` that requested them.  Restoring that history and sending
        it to the opencode gateway returned HTTP 400 ("An assistant message
        with 'tool_calls' must be followed by tool messages responding to each
        'tool_call_id'. (insufficient tool messages following tool_calls
        message)").  The unanswered calls must be stripped; the assistant text
        stays."""
        from agent import _project_chat_history

        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": "searching",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "real result"},
            # duplicate web_search whose result was a steering NOTE -> projected away
            {
                "role": "assistant",
                "content": "that search was unnecessary",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": "NOTE: This exact call has now been executed 2 time(s)",
            },
            {
                "role": "assistant",
                "content": "done",
                "tool_calls": [
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c3",
                "content": "NOTE: This exact call has now been executed 3 time(s)",
            },
        ]
        projected = _project_chat_history(messages)
        # Every surviving assistant tool_call is answered by a tool message.
        announced = {
            str(tc["id"])
            for m in projected
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        }
        answered = {
            str(m.get("tool_call_id")) for m in projected if m.get("role") == "tool"
        }
        assert announced <= answered
        assert announced == {"c1"}
        # The assistant narration survives as plain text (no orphaned call).
        assert "that search was unnecessary" in [m.get("content") for m in projected]

    def test_repair_keeps_answered_calls_and_drops_empty_orphan(self):
        """A partially answered batch keeps its answered calls; an orphan with
        neither content nor calls is dropped entirely."""
        from agent import _repair_unanswered_tool_calls

        messages = [
            {"role": "system", "content": "SYS"},
            {
                "role": "assistant",
                "content": "mixed",
                "tool_calls": [{"id": "a"}, {"id": "b"}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "gone"}]},
            {"role": "assistant", "content": "tail"},
        ]
        out = _repair_unanswered_tool_calls(messages)
        assert [m.get("content") for m in out] == ["SYS", "mixed", "ok", "tail"]
        assert out[1]["tool_calls"] == [{"id": "a"}]

    def test_trim_repairs_unanswered_tool_calls(self):
        """The repair also runs inside _trim_chat_history (the live-session
        bound path), not just the projection."""
        from agent import _trim_chat_history

        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "orphan",
                "tool_calls": [
                    {"id": "nope", "function": {"name": "read", "arguments": "{}"}}
                ],
            },
            {"role": "user", "content": "next"},
        ]
        trimmed = _trim_chat_history(messages)
        assert not any(
            m.get("role") == "assistant" and "tool_calls" in m for m in trimmed
        )
        assert trimmed[2]["content"] == "orphan"

    def test_duplicate_tool_responses_dropped_within_run(self):
        """A second tool response for an id already answered in the same run
        must be dropped — strict gateways reject extras with HTTP 400
        ("Messages with role 'tool' must be a response to a preceding message
        with 'tool_calls'").  A later turn may reuse the id legitimately, so
        the dedupe must be run-scoped, not global."""
        from agent import _drop_orphan_tool_messages

        messages = [
            {"role": "system", "content": "SYS"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "real result"},
            # duplicate response for the same run -> must be dropped
            {"role": "tool", "tool_call_id": "c1", "content": "NOTE: Not executed"},
            # a LATER turn reusing the same id -> must be kept
            {"role": "user", "content": "again"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "second turn result"},
        ]
        cleaned = _drop_orphan_tool_messages(messages)
        tool_msgs = [m["content"] for m in cleaned if m["role"] == "tool"]
        assert tool_msgs == ["real result", "second turn result"]

    def test_trim_boundary_orphan_dropped(self):
        """When trimming cuts between an assistant tool_calls message and its
        tool result, the surviving orphan tool message is dropped."""
        from agent import _MAX_CHAT_MESSAGES, _trim_chat_history

        messages = [{"role": "system", "content": "SYS"}]
        # Assistant with tool_calls early (dropped by the trim window)…
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "cut",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            }
        )
        # …its tool result late (inside the kept window) → orphan.
        messages += [
            {"role": "user", "content": f"filler-{i}"}
            for i in range(_MAX_CHAT_MESSAGES - 3)
        ]
        messages.append({"role": "tool", "tool_call_id": "cut", "content": "res"})
        messages.append({"role": "user", "content": "end"})

        trimmed = _trim_chat_history(messages)
        assert len(trimmed) == _MAX_CHAT_MESSAGES - 1  # system + tail, orphan removed
        assert not any(m.get("tool_call_id") == "cut" for m in trimmed)

    def test_clear_history_deletes_file(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"
        history_file.write_text(
            json.dumps([{"role": "user", "content": "hi"}]),
            encoding="utf-8",
        )
        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            assert agent._chat_history
            agent.clear_history()
            assert agent._chat_history == []
            assert not history_file.exists()


class TestPersistentMemory:
    """Cross-session memory (agent_memory.json) must survive REPL restarts."""

    def _write_history(self, tmp_path):
        history_file = tmp_path / "chat_history.json"
        history_file.write_text("[]", encoding="utf-8")
        return str(history_file)

    def test_loads_memory_from_previous_session(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        memory_file = tmp_path / "agent_memory.json"
        memory_file.write_text(
            json.dumps(
                {
                    "files_read": ["a.py", "b.py"],
                    "semantic_index": {"word": [1, 2, 3]},
                    "knowledge_graph": {"nodes": ["n1"]},
                    "working_memory": ["note"],
                    "history": [{"role": "user", "content": "old"}],
                }
            ),
            encoding="utf-8",
        )
        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", self._write_history(tmp_path)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(memory_file)),
        ):
            agent = Agent(workspace=".")
            assert agent._files_read == {"a.py", "b.py"}
            assert agent._semantic_index == {"word": {1, 2, 3}}
            assert agent._knowledge_graph == {"nodes": ["n1"]}
            assert agent._working_memory == ["note"]
            assert agent._history == [{"role": "user", "content": "old"}]

    def test_missing_memory_file_defaults(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", self._write_history(tmp_path)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(tmp_path / "none.json")),
        ):
            agent = Agent(workspace=".")
            assert agent._files_read == set()
            assert agent._semantic_index == {}
            assert agent._knowledge_graph == {}
            assert agent._working_memory == []
            assert agent._history == []

    def test_corrupt_memory_file_defaults(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        memory_file = tmp_path / "agent_memory.json"
        memory_file.write_text("{not valid json", encoding="utf-8")
        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", self._write_history(tmp_path)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(memory_file)),
        ):
            agent = Agent(workspace=".")
            assert agent._files_read == set()
            assert agent._semantic_index == {}
            assert agent._knowledge_graph == {}

    def test_clear_history_removes_memory_file(self, tmp_path):
        from unittest.mock import patch
        from agent import Agent

        memory_file = tmp_path / "agent_memory.json"
        memory_file.write_text(
            json.dumps(
                {
                    "files_read": ["a.py"],
                    "semantic_index": {},
                    "knowledge_graph": {},
                    "working_memory": [],
                    "history": [],
                }
            ),
            encoding="utf-8",
        )
        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", self._write_history(tmp_path)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(memory_file)),
        ):
            agent = Agent(workspace=".")
            assert agent._files_read == {"a.py"}
            agent.clear_history()
            assert agent._files_read == set()
            assert agent._knowledge_graph == {}
            assert not memory_file.exists()

    def test_chat_nlp_persists_memory(self, tmp_path):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        memory_file = tmp_path / "agent_memory.json"

        class FakeLLM:
            async def chat(self, messages, tools=None, **kwargs):
                return "done"

        with (
            patch("agent.CHAT_HISTORY_JSON_PATH", self._write_history(tmp_path)),
            patch("agent.AGENT_MEMORY_JSON_PATH", str(memory_file)),
        ):
            agent = Agent(workspace=".")
            agent.llm = FakeLLM()
            agent._files_read = {"a.py", "b.py"}
            agent._working_memory = ["note"]
            agent._knowledge_graph = {
                "facts": {"kg-command": {"value": "user's own text", "ts": "x"}}
            }
            agent._build_semantic_index(["hello"], 0)

            async def run():
                await agent.chat_nlp("hello")

            asyncio.run(run())

            assert memory_file.exists()
            saved = json.loads(memory_file.read_text(encoding="utf-8"))
            assert saved["files_read"] == ["a.py", "b.py"]
            assert saved["working_memory"] == ["note"]
            assert saved["knowledge_graph"] == {
                "facts": {"kg-command": {"value": "user's own text", "ts": "x"}}
            }
            assert "hello" in saved["semantic_index"]
            assert saved["history"] == []


class TestNoProgressGuard:
    """The loop must not be bounded by call count alone: a model that keeps
    making DISTINCT calls without changing anything gets nudged, then forced
    to synthesize — while edits reset the progress counter."""

    def test_many_repeated_calls_without_new_discovery_forces_synthesis(self):
        """Repeating known calls (no new files/searches) is the genuine stuck
        signal — distinct reads count as progress (audits run to completion)."""
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("read", {"path": "b.py"}),
                ("read", {"path": "a.py"}),
                ("read", {"path": "b.py"}),
                ("read", {"path": "a.py"}),
                ("read", {"path": "b.py"}),
                ("read", {"path": "a.py"}),
                "I only explored — here is my answer.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(
            max_iterations=50,
            no_mutation_limit=3,
            force_after_no_mutation=5,
        )
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.termination_reason == "no_progress"
        assert executed == ["read"] * 7
        assert final_text == "I only explored — here is my answer."
        # The nudge is injected exactly once, after 3 repeating calls:
        # absent from the first LLM call, present (as a single message) in the last.
        nudge_in_first = any(
            str(m.get("content")).startswith("NOTE: You have now made")
            for m in fake.calls[0][0]
        )
        nudge_in_last = sum(
            1
            for m in fake.calls[-1][0]
            if str(m.get("content")).startswith("NOTE: You have now made")
        )
        assert not nudge_in_first
        assert nudge_in_last == 1
        # Steering notes must not leak into the returned history.
        assert not any(
            "without discovering anything new" in str(m.get("content"))
            for m in messages
        )

    def test_read_only_audit_runs_to_completion(self):
        """A read-only task that keeps discovering NEW files must never be
        stopped by the progress guard — it runs until the model answers."""
        fake = _ScriptedLLM(
            [("read", {"path": f"file{i}.py"}) for i in range(8)]
            + ["Audit complete — no vulnerabilities found."]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(
            max_iterations=50,
            no_mutation_limit=3,
            force_after_no_mutation=5,
        )
        final_text, _ = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.termination_reason == "answer"
        assert executed == ["read"] * 8
        assert final_text == "Audit complete — no vulnerabilities found."

    def test_edit_resets_progress_counter(self):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("read", {"path": "b.py"}),
                ("write", {"path": "b.py", "content": "x"}),
                ("read", {"path": "c.py"}),
                ("read", {"path": "d.py"}),
                ("read", {"path": "e.py"}),
                "Edited and done.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(
            max_iterations=50,
            no_mutation_limit=2,
            force_after_no_mutation=4,
        )
        final_text, _ = _loop_runner_sync(runner, fake, execute_tool)

        # 2 reads -> counter 2 (nudge) -> write resets to 0 -> 3 reads reach 3
        # (< force 4) -> the model then answers; no forced synthesis.
        assert runner.termination_reason == "answer"
        assert executed == ["read", "read", "write", "read", "read", "read"]
        assert final_text == "Edited and done."

    def test_writes_keep_loop_running_far_past_default_cap(self):
        """With edits between reads, a run may far exceed any small cap — the
        progress guard must not stop a genuinely working model."""
        script: list = []
        for i in range(12):
            script.append(("read", {"path": f"f{i}.py"}))
            script.append(
                ("edit", {"path": f"f{i}.py", "old_text": "a", "new_text": "b"})
            )
        script.append("All twelve files updated.")
        fake = _ScriptedLLM(script)
        executed = []

        async def execute_tool(name, args):
            executed.append(name)
            return "x"

        runner = ToolLoopRunner(max_iterations=150)
        final_text, _ = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.termination_reason == "answer"
        assert len(executed) == 24
        assert final_text == "All twelve files updated."


class TestAutoContinue:
    """chat_nlp must keep working when a run ends on budget/stuck or with an
    unfinished answer — the model cannot predict its own tool budget."""

    @staticmethod
    def _seq_llm(responses):
        """A fake LLM that replays a fixed sequence; dict entries become tool
        calls, strings become plain-text answers."""

        class SeqLLM:
            def __init__(self):
                self.responses = list(responses)
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                step = self.responses.pop(0)
                if isinstance(step, dict):
                    return json.dumps(
                        {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": json.dumps(step["args"]),
                                    },
                                }
                            ],
                        }
                    )
                return step

        return SeqLLM()

    def _run(self, tmp_path, seq_llm):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"
        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            agent.llm = seq_llm

            async def go():
                await agent.chat_nlp("finish the task")

            asyncio.run(go())
            return agent, seq_llm

    def test_continues_after_incomplete_answer(self, tmp_path):
        llm = self._seq_llm(
            [
                {"args": {"query": "x"}},
                "The budget was exhausted — I would need one more call to finish.",
                "All done.",
            ]
        )
        agent, llm = self._run(tmp_path, llm)
        # Run 1 (tool call + incomplete answer) + run 2 (final answer).
        assert llm.calls == 3
        assert agent._chat_history[-1]["role"] == "assistant"
        assert agent._chat_history[-1]["content"] == "All done."
        # The continuation note must not leak into the persisted history.
        assert not any(
            m.get("role") == "system" and "CONTINUE THE TASK" in str(m.get("content"))
            for m in agent._chat_history
        )

    def test_continuation_is_capped(self, tmp_path):
        from agent import _MAX_CHAINED_RUNS

        # Distinct answers per run: only the cap bounds the chaining (an
        # identical repeat would trip the repeat-guard instead, which has its
        # own dedicated test).
        llm = self._seq_llm(
            [
                f"The tool budget is exhausted, I still need more calls — attempt {i}."
                for i in range(20)
            ]
        )
        agent, llm = self._run(tmp_path, llm)
        # Initial run + _MAX_CHAINED_RUNS continuations, no infinite loop.
        assert llm.calls == 1 + _MAX_CHAINED_RUNS
        assert agent._chat_history[-1]["role"] == "assistant"

    def test_no_continuation_on_complete_answer(self, tmp_path):
        llm = self._seq_llm(["Done — everything is implemented and tested."])
        agent, llm = self._run(tmp_path, llm)
        assert llm.calls == 1
        assert agent._chat_history[-1]["content"].startswith("Done")

    def test_continues_after_cap_with_tool_use(self, tmp_path):
        """A cap-ended run must chain a new run that uses tools again before
        answering. ToolLoopRunner is patched to max_iterations=3 so the cap
        hits quickly — calls are DISTINCT so the stuck guard does not fire."""
        import asyncio
        from unittest.mock import patch
        from agent import Agent
        from agent_core.llm.tool_loop import ToolLoopRunner

        history_file = tmp_path / "chat_history.json"

        class CapLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                continued = any(
                    "CONTINUE THE TASK" in str(m.get("content", "")) for m in messages
                )
                if continued:
                    return "All done now."
                return json.dumps(
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "search",
                                    "arguments": json.dumps(
                                        {"query": f"x{self.calls}"}
                                    ),
                                },
                            }
                        ],
                    }
                )

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            with patch(
                "agent.ToolLoopRunner",
                lambda *a, **k: ToolLoopRunner(max_iterations=3),
            ):
                agent = Agent(workspace=".")
                llm = CapLLM()
                agent.llm = llm

                async def go():
                    await agent.chat_nlp("finish the task")

                asyncio.run(go())

        # Run 1: 3 loop calls + 1 forced synthesis + 1 empty-synthesis retry
        # (the fake returns empty content for the forced calls).
        # Run 2: 1 call — the fake sees the continuation note and answers.
        assert llm.calls == 6
        assert agent._chat_history[-1]["content"] == "All done now."

    def test_no_continuation_after_stuck(self, tmp_path):
        """A stuck run (repeated identical calls) must NOT auto-continue — the
        model already proved it cannot progress, so chaining would only re-enter
        the same loop."""
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"

        class StuckLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls <= 3:
                    return json.dumps(
                        {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": json.dumps({"query": "same"}),
                                    },
                                }
                            ],
                        }
                    )
                return "I cannot make progress — here is my answer."

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            llm = StuckLLM()
            agent.llm = llm

            async def go():
                await agent.chat_nlp("finish the task")

            asyncio.run(go())

        # 3 loop calls + 1 forced synthesis — and NOTHING more: no chain.
        assert llm.calls == 4
        assert (
            agent._chat_history[-1]["content"]
            == "I cannot make progress — here is my answer."
        )

    def test_no_continuation_after_no_progress(self, tmp_path):
        """A no_progress run must not auto-continue either."""
        import asyncio
        from unittest.mock import patch
        from agent import Agent
        from agent_core.llm.tool_loop import ToolLoopRunner

        history_file = tmp_path / "chat_history.json"

        class ExploreLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls <= 6:
                    # Alternating known reads: no new discovery → stuck counter.
                    path = f"f{1 if self.calls % 2 == 1 else 2}.py"
                    return json.dumps(
                        {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": path}),
                                    },
                                }
                            ],
                        }
                    )
                return "Exploration only — here is my answer."

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            with patch(
                "agent.ToolLoopRunner",
                lambda *a, **k: ToolLoopRunner(
                    max_iterations=50,
                    no_mutation_limit=2,
                    force_after_no_mutation=4,
                ),
            ):
                agent = Agent(workspace=".")
                llm = ExploreLLM()
                agent.llm = llm

                async def go():
                    await agent.chat_nlp("finish the task")

                asyncio.run(go())

        # 6 alternating repeated reads (no new discovery) + 1 forced synthesis.
        # The answer carries no unfinished-work markers → no chain.
        assert llm.calls == 7
        assert (
            agent._chat_history[-1]["content"]
            == "Exploration only — here is my answer."
        )


class TestDisplayModes:
    """The display_mode flag shapes what is printed to stdout WITHOUT changing
    what the model receives or the returned history/final text."""

    def test_default_runner_is_verbose(self):
        from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

        runner = ToolLoopRunner(max_iterations=5)
        assert runner.display_mode == DisplayMode.VERBOSE

    def test_clean_prints_reason_line_before_tool_and_summarizes_result(self):
        """CLEAN mode must emit a [reason] line before each [tool], and summarize
        the result (N lines returned + snippet), while the model still gets the
        full payload in the role:tool message."""
        from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "big.py"}),
                "Done.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append((name, args))
            return "line0\n" + "x" * 4000

        runner = ToolLoopRunner(max_iterations=5, display_mode="clean")
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.display_mode == DisplayMode.CLEAN
        assert executed == [("read", {"path": "big.py"})]
        # The model receives the full result verbatim.
        tool_msg = next(m for m in messages if m["role"] == "tool")
        assert "line0" in tool_msg["content"] and len(tool_msg["content"]) > 1500
        assert final_text == "Done."

    def test_clean_reason_line_is_plain_language_no_tool_dump(self, capsys):
        """CLEAN's [reason] line must state the purpose in human words, never
        as a tool name + argument dump (regression: it printed
        ``read(path=a.py) — to inspect a.py``, which showed the user exactly
        which tool implements the action)."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="clean")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        # The reason is a plain-language purpose sentence.
        assert "[reason] to inspect a.py" in out
        # Never the tool-name dump.
        assert "read(path=a.py)" not in out
        # CLEAN never echoes [tool] at all (VERBOSE-only affordance).
        assert "[tool]" not in out

    def test_clean_reason_uses_model_narration_when_present(self, capsys):
        """When the model wrote narration, the reason line IS that narration
        (the model's own reasoning), not a tool dump."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}, "I will read the file to check it."),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="clean")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[reason] I will read the file to check it." in out
        assert "read(path=a.py)" not in out

    def test_clean_reason_cites_evidence_in_words(self, capsys):
        """CLEAN's reason diagnoses from the previous result's proof, phrased
        in words — never as a raw tool dump."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("search", {"query": "symbol"}),
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "Found 14 matches in 6 files"

        runner = ToolLoopRunner(max_iterations=5, display_mode="clean")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        reason_lines = [ln for ln in out.splitlines() if "[reason]" in ln]
        # Second call's reason cites the evidence in words.
        assert any("14 matches" in ln for ln in reason_lines)
        dumps = [
            ln for ln in reason_lines if "read(path=" in ln or "search(query=" in ln
        ]
        assert not dumps

    def test_quiet_suppresses_tool_and_result_stdout_but_keeps_model_payload(self):
        """QUIET hides [tool]/[result] from stdout, yet the full result is still
        fed to the model as a role:tool message and final text/history unchanged."""
        from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append((name, args))
            return "full-result-content"

        runner = ToolLoopRunner(max_iterations=5, display_mode="quiet")
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.display_mode == DisplayMode.QUIET
        assert executed == [("read", {"path": "a.py"})]
        tool_msg = next(m for m in messages if m["role"] == "tool")
        assert tool_msg["content"] == "full-result-content"  # full payload intact
        assert final_text == "Answer."

    def test_intent_mode_is_parsed_and_shows_intent_before_tool(self, capsys):
        """INTENT mode prints an [intent] block (plain-language intent) for the
        LLM round BEFORE the tool executes, and the model still gets the payload.

        INTENT is human language only: the planned action is stated as a plain
        ``intent:`` sentence, never as a tool name + argument dump, and no
        ``[tool]`` echo line is printed at all."""
        from agent_core.config import AgentDisplayMode, _parse_display_mode
        from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

        assert _parse_display_mode("intent") == AgentDisplayMode.INTENT

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )
        order: list[str] = []

        async def execute_tool(name, args):
            order.append("tool")
            return "full-result-content"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.display_mode == DisplayMode.INTENT
        out = capsys.readouterr().out
        assert "[intent 1]" in out
        # The planned call is stated in plain words, not as a tool dump.
        assert "intent: to inspect a.py" in out
        # INTENT never shows the tool name + arguments echo.
        assert "read(path=a.py)" not in out
        assert "[tool]" not in out
        # Intent is printed before the result of the action.
        assert out.index("[intent 1]") < out.index("[result]")
        tool_msg = next(m for m in messages if m["role"] == "tool")
        assert tool_msg["content"] == "full-result-content"
        assert final_text == "Answer."

    def test_intent_bare_tool_calls_get_short_why_lines(self, capsys):
        """A bare tool-call round (no narration — the common case) still
        explains every planned call with plain-language ``intent:`` and
        ``why:`` lines — never a tool name + argument dump."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[intent 1]" in out
        # Plain-language intent stated; tool dump never shown.
        assert "intent: to inspect a.py" in out
        assert "why: to inspect a.py" in out
        assert "read(path=a.py)" not in out

    def test_intent_narration_is_printed_in_full(self, capsys):
        """When the model DID write narration, it is the intent explanation
        and must be printed in full — never truncated.  Every planned call
        also gets a ``why:`` line so no intent is ever an unexplained bare call."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        long_note = (
            "I will read the file to check its structure before editing. "
            + "padding " * 400
        )
        assert len(long_note) > 1200  # the old display cut narration at 1200
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}, long_note),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[intent 1]" in out
        # Tail of the narration is present -> nothing was cut off.
        assert long_note.split()[-1] in out
        # Every planned call carries a why: explanation, even with narration.
        assert "why: to inspect a.py" in out

    def test_intent_block_printed_for_every_llm_round(self, capsys):
        """INTENT mode writes one block per LLM round, not just the first."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("search", {"query": "symbol"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[intent 1]" in out
        assert "[intent 2]" in out
        assert out.index("[intent 1]") < out.index("[intent 2]")
        # Round 2 is also explained (bare call -> heuristic why).
        assert "why: to locate 'symbol' in the workspace" in out

    def test_intent_proof_line_uses_previous_result(self, capsys):
        """INTENT mode prints a ``proof:`` line from the previous result, and
        the next round's ``why:`` diagnoses from that evidence."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}),
                ("edit", {"path": "a.py", "old_text": "x", "new_text": "y"}),
                "Answer.",
            ]
        )
        results = []

        async def execute_tool(name, args):
            if name == "read":
                results.append("content of a.py\nline with x here\n")
                return results[-1]
            results.append("[verify] py_compile OK: a.py")
            return results[-1]

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        # Round 2's intent block shows the proof from round 1's result.
        round2 = out.split("[intent 2]")[-1]
        assert "proof: content of a.py" in round2
        # Round 2's why diagnoses from the proof (previous read result).
        assert "why: to patch a.py" in round2

    def test_intent_why_diagnoses_from_proof_when_model_gives_no_reason(self, capsys):
        """The ``why:`` line must show the model's REASONING, not just a canned
        verb: when the round carries no narration, the explanation is built
        from the previous result's proof — i.e. the evidence that motivated
        the call — instead of the bare tool-name heuristic."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("search", {"query": "symbol"}),
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "Found 14 matches in 6 files"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        round2 = out.split("[intent 2]")[-1]
        why = next(ln for ln in round2.splitlines() if "why:" in ln)
        # The reason cites the evidence from the previous result...
        assert "14 matches" in why
        # ...not merely the canned heuristic, which must not be the whole reason.
        assert why.strip() != "why: to inspect a.py"

    def test_intent_why_degrades_cleanly_without_proof(self, capsys):
        """With no previous result there is no evidence to reason from, so the
        ``why:`` falls back to the plain heuristic with no dangling separator."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM([("read", {"path": "a.py"}), "Answer."])

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "why: to inspect a.py" in out

    def test_intent_proof_line_is_not_repeated_after_result(self, capsys):
        """The ``proof:`` line must appear ONCE — in the next round's intent
        block, where the ``why:`` consumes it.  Printing it again right after
        ``[result]`` repeated the identical line on screen (regression)."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("search", {"query": "symbol"}),
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "Found 14 matches in 6 files"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        # Round 2's intent block still carries the proof (the feature survives)...
        assert "proof: Found 14 matches in 6 files" in out
        # ...but exactly once: no duplicate right after the [result] line.
        assert out.count("proof: Found 14 matches in 6 files") == 1
        # The result block is immediately followed by the next intent block.
        round1 = out.split("[intent 2]")[0]
        assert "proof:" not in round1

    def test_summarize_result_does_not_repeat_verify_line(self):
        """``_summarize_result`` hoists the ``[verify] py_compile`` line above
        the summary; it must not also leave it in the body, which printed the
        same verification line twice under ``[result]`` (regression)."""
        from agent_core.llm.tool_loop import _summarize_result

        summary = _summarize_result(
            "edit", "Written a.py\n[verify] py_compile OK: a.py\n"
        )
        assert "[verify] py_compile OK: a.py" in summary
        assert summary.count("[verify] py_compile OK: a.py") == 1

    def test_summarize_proof_returns_empty_string_when_nothing_proved(self):
        """``_summarize_proof`` must signal "no proof" with ``""`` — the single
        source of truth callers gate on.  A placeholder sentence made callers
        re-detect emptiness by matching that text, which desynced silently if
        the wording changed."""
        from agent_core.llm.tool_loop import _summarize_proof

        assert _summarize_proof("") == ""
        assert _summarize_proof("   \n  \n") == ""
        # Real evidence is still returned verbatim.
        assert _summarize_proof("Found 3 matches") == "Found 3 matches"

    def test_intent_prints_no_proof_line_when_result_proved_nothing(self, capsys):
        """A result that proved nothing yields no ``proof:`` line (no dangling
        placeholder), and the ``why:`` still degrades to the plain heuristic.

        The result is WHITESPACE-ONLY on purpose: that is the discriminating
        input — the old code treated a truthy-but-blank result as evidence and
        printed ``proof: empty result — no proof yet``.
        """
        from agent_core.llm.tool_loop import ToolLoopRunner

        fake = _ScriptedLLM(
            [
                ("search", {"query": "symbol"}),
                ("read", {"path": "a.py"}),
                "Answer.",
            ]
        )

        async def execute_tool(name, args):
            return "   \n  \n"

        runner = ToolLoopRunner(max_iterations=5, display_mode="intent")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "proof:" not in out
        assert "no proof yet" not in out
        # No evidence -> no bogus "because the last step showed" claim.
        assert "because the last step showed" not in out
        assert "why: to inspect a.py" in out

    def test_clean_folds_narration_preamble_in_chat_nlp(self, tmp_path):
        """In CLEAN mode chat_nlp folds a stray 'I will ...' narration into a
        short preamble so the report reads as one coherent answer."""
        import asyncio
        import io
        import os
        from unittest.mock import patch
        from agent_core.config import AgentDisplayMode

        history_file = tmp_path / "chat_history.json"

        class NarrationLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    # Narration that ALSO carries a tool call — exercises both the
                    # [reason] line (CLEAN) and the preamble folding on a real call.
                    return json.dumps(
                        {
                            "content": "I will read the file and then answer.",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "a.py"}),
                                    },
                                }
                            ],
                        }
                    )
                # A plain text answer (no tool_calls) — this is the final answer.
                return "I will read the file and then answer."

        from agent import Agent
        from rich.console import Console as _RealConsole

        class _BufferedConsole(_RealConsole):
            """rich writes through Console.file, bypassing patched print;
            route every instance's output into one shared buffer."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.file = buf

        buf = io.StringIO()
        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)), patch.dict(
            os.environ, {"AGENT_DISPLAY_MODE": "clean"}
        ):
            agent = Agent(workspace=".")
            agent.llm = NarrationLLM()
            captured: list[str] = []

            def _spy(*a, **k):
                text = " ".join(str(x) for x in a) if a else ""
                captured.append(text)

            with patch("builtins.print", side_effect=_spy), patch(
                "agent._resolve_display_mode", return_value=AgentDisplayMode.CLEAN
            ), patch("rich.console.Console", _BufferedConsole):

                async def go():
                    await agent.chat_nlp("read a.py")

                asyncio.run(go())
        assert agent.llm.calls == 2  # tool-narration turn + final-answer turn
        # CLEAN mode printed a [reason] line before the executed tool call.
        reason_lines = [c for c in captured if "[reason]" in str(c)]
        assert reason_lines, "CLEAN should emit a [reason] line per executed call"
        # The final answer is rendered through rich (Console.file), which
        # bypasses patched builtins.print — capture it on the buffer.
        out = buf.getvalue()
        # The final printed answer must be folded into a preamble (not raw narration).
        assert "Plan: I will read" in out

    def test_quiet_chat_nlp_only_prints_final_answer(self, tmp_path, capsys):
        """In QUIET mode chat_nlp must not print [tool]/[result] lines; only the
        final answer is emitted and history persists normally."""
        import asyncio
        from unittest.mock import patch
        from agent_core.config import AgentDisplayMode

        history_file = tmp_path / "chat_history.json"

        class QuietLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps(
                        {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "a.py"}),
                                    },
                                }
                            ],
                        }
                    )
                return "Final quiet answer."

        from agent import Agent

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            agent.llm = QuietLLM()
            with patch(
                "agent._resolve_display_mode", return_value=AgentDisplayMode.QUIET
            ):

                async def go():
                    await agent.chat_nlp("read a.py")

                asyncio.run(go())
        assert agent._chat_history[-1]["role"] == "assistant"
        assert agent._chat_history[-1]["content"] == "Final quiet answer."
        # QUIET hides tool activity but MUST still print the final answer.
        out = capsys.readouterr().out
        assert "Final quiet answer." in out
        assert "[tool]" not in out

    def test_verbose_tool_line_shows_full_run_command(self, capsys):
        """The [tool] line must render a long run(command=...) in FULL — no
        mid-command '...' truncation (regression: _fmt_args cut every value
        >60 chars, making shell commands unreadable)."""
        from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

        command = (
            "cd /d D:\\Dev\\Agent1 && git stash && "
            'python -m pytest "tests/test_flow_control.py" -q'
        )
        assert len(command) > 60
        fake = _ScriptedLLM(
            [
                ("run", {"command": command}),
                "Done.",
            ]
        )
        executed = []

        async def execute_tool(name, args):
            executed.append((name, args))
            return "ok"

        runner = ToolLoopRunner(max_iterations=5)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)

        assert runner.display_mode == DisplayMode.VERBOSE
        # The executor receives the full command verbatim (model→tool contract).
        assert executed == [("run", {"command": command})]
        out = capsys.readouterr().out
        assert "[tool]" in out
        assert command in out  # full command rendered
        assert "command=" in out
        # No mid-command ellipsis after the command= prefix.
        assert "command=" + command[:57] + "..." not in out
        assert final_text == "Done."

    def test_non_command_args_still_truncate_on_tool_line(self, capsys):
        """The 60-char cap must remain for non-command values (paths, queries)
        so read/search/write lines stay compact."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        long_path = "x" * 120
        fake = _ScriptedLLM(
            [
                ("read", {"path": long_path}),
                "Done.",
            ]
        )

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=5)
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[tool]" in out
        assert long_path not in out  # long path still truncated
        assert "..." in out  # ellipsis still used for non-commands
        assert long_path[:57] + "..." in out

    def test_clean_reason_line_shows_full_run_command(self, capsys):
        """CLEAN mode's [reason] line must also render the full run command."""
        from agent_core.llm.tool_loop import ToolLoopRunner

        command = (
            "cd /d D:\\Dev\\Agent1 && git stash && "
            'python -m pytest "tests/test_flow_control.py" -q'
        )
        fake = _ScriptedLLM(
            [
                ("run", {"command": command}),
                "Done.",
            ]
        )

        async def execute_tool(name, args):
            return "ok"

        runner = ToolLoopRunner(max_iterations=5, display_mode="clean")
        _loop_runner_sync(runner, fake, execute_tool)

        out = capsys.readouterr().out
        assert "[reason]" in out
        assert command in out  # full command on the reason line too


class TestLLMBadBehaviorDetection:
    """chat_nlp must DETECT bad LLM behavior instead of surfacing it as an
    answer: provider errors (reasoning-budget exhaustion, HTTP failures) get a
    distinct [llm-error] block and never auto-continue; byte-identical
    incomplete answers stop chaining."""

    def test_llm_error_surfaced_and_not_chained(self, tmp_path, capsys):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"

        class ErrorLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                return (
                    "[Error: model consumed 4000 reasoning bytes with no output — "
                    "reasoning models burn their budget thinking. Retry with "
                    "disable_thinking=True (injects /no_think for Nemotron-3).]"
                )

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            llm = ErrorLLM()
            agent.llm = llm

            async def go():
                await agent.chat_nlp("fix the bug")

            asyncio.run(go())

        # Exactly one LLM call: the error must NOT be chained or retried as an answer.
        assert llm.calls == 1
        out = capsys.readouterr().out
        assert "[llm-error]" in out
        assert "reasoning" in out
        # The raw error must not be printed as the green final answer.
        assert "model consumed 4000 reasoning" in out  # shown inside the error block
        assert (
            agent._chat_history[-1]["role"] == "user"
        )  # no fake assistant answer saved

    def test_repeated_identical_incomplete_answer_stops_chaining(
        self, tmp_path, capsys
    ):
        import asyncio
        from unittest.mock import patch
        from agent import Agent

        history_file = tmp_path / "chat_history.json"

        class RepeatingLLM:
            def __init__(self):
                self.calls = 0

            async def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                # Signals unfinished work -> auto-continue would chain.
                return "I could not complete the analysis yet — would need more budget."

        with patch("agent.CHAT_HISTORY_JSON_PATH", str(history_file)):
            agent = Agent(workspace=".")
            llm = RepeatingLLM()
            agent.llm = llm
            # The stop notice is part of the display-mode contract: it is
            # suppressed in QUIET. A real terminal session is not quiet, so
            # pin CLEAN explicitly - the ambient AGENT_DISPLAY_MODE env var
            # must not decide whether this user-visible line is printed.
            # chat_nlp resolves the mode through _resolve_display_mode on
            # every turn (it never reads agent.display_mode), so patch the
            # resolver, not the attribute.
            with patch(
                "agent._resolve_display_mode",
                return_value=AgentDisplayMode.CLEAN,
            ):

                async def go():
                    await agent.chat_nlp("analyze the project")

                asyncio.run(go())

        # First run + one chained run that repeats the SAME answer -> stopped.
        assert llm.calls == 2
        out = capsys.readouterr().out
        assert "repeated the same answer" in out


class TestReasoningSummaryDisplay:
    """A model that leaks ``<think>`` content is summarized, never printed."""

    def test_quiet_replaces_leaked_reasoning_with_summary(self, capsys):
        fake = _ScriptedLLM(
            [
                (
                    "read",
                    {"path": "a.py"},
                    "<think>secret chain of thought</think>Checking the file.",
                ),
                "done",
            ]
        )
        calls = []

        async def summarize(reasoning, visible):
            calls.append((reasoning, visible))
            return "Inspecting a.py to verify the change."

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=3, display_mode="quiet")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        out = capsys.readouterr().out
        assert "secret chain of thought" not in out
        assert "Inspecting a.py to verify the change." in out
        assert calls == [("secret chain of thought", "Checking the file.")]

    def test_intent_mode_also_summarizes_reasoning(self, capsys):
        fake = _ScriptedLLM(
            [
                (
                    "read",
                    {"path": "a.py"},
                    "<think>secret chain of thought</think>Checking the file.",
                ),
                "done",
            ]
        )

        async def summarize(reasoning, visible):
            return "Inspecting a.py to verify the change."

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=3, display_mode="intent")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        out = capsys.readouterr().out
        assert "secret chain of thought" not in out
        assert "Inspecting a.py to verify the change." in out

    def test_failed_summary_falls_back_to_visible_narration(self, capsys):
        fake = _ScriptedLLM(
            [
                (
                    "read",
                    {"path": "a.py"},
                    "<think>secret chain of thought</think>Checking the file.",
                ),
                "done",
            ]
        )

        async def summarize(reasoning, visible):
            return ""

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=3, display_mode="quiet")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        out = capsys.readouterr().out
        assert "secret chain of thought" not in out
        assert "Checking the file." in out

    def test_summary_is_cached_per_reasoning_text(self, capsys):
        thinking = "<think>same reasoning</think>Visible."
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}, thinking),
                ("read", {"path": "b.py"}, thinking),
                "done",
            ]
        )
        calls = []

        async def summarize(reasoning, visible):
            calls.append(reasoning)
            return "Cached summary."

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=4, display_mode="quiet")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        assert calls == ["same reasoning"]
        assert capsys.readouterr().out.count("Cached summary.") == 2

    def test_empty_think_tags_and_tool_artifacts_are_stripped(self, capsys):
        fake = _ScriptedLLM(
            [
                (
                    "read",
                    {"path": "a.py"},
                    "<think></think><think></think></arg_value>"
                    "<think></think></think>",
                ),
                "done",
            ]
        )
        calls = []

        async def summarize(reasoning, visible):
            calls.append(reasoning)
            return "should not be used"

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=3, display_mode="quiet")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        out = capsys.readouterr().out
        assert "<think>" not in out
        assert "</arg_value>" not in out
        assert calls == []

    def test_text_without_reasoning_never_calls_summarizer(self, capsys):
        fake = _ScriptedLLM(
            [
                ("read", {"path": "a.py"}, "Plain narration."),
                "done",
            ]
        )
        calls = []

        async def summarize(reasoning, visible):
            calls.append(reasoning)
            return "should not be used"

        async def execute_tool(name, args):
            return "content"

        runner = ToolLoopRunner(max_iterations=3, display_mode="quiet")
        asyncio.run(
            runner.run(
                messages=[{"role": "user", "content": "go"}],
                llm_chat_fn=_make_llm_chat_fn(fake),
                execute_tool_fn=execute_tool,
                tools=None,
                reasoning_summary_fn=summarize,
            )
        )

        assert calls == []
        assert "Plain narration." in capsys.readouterr().out


class TestIntentMismatchGuard:
    """Flint-v1.1 loop (2026-12-10): the narration announced "I'll write the
    test file now" for six consecutive rounds while every emitted call was a
    read-only run command.  Each command DIFFERED, so the exact-duplicate guard
    never fired; each new command counted as discovery, so the progress guard
    never fired; the results differed, so the same-result streak never fired.
    The loop only halted when an identical FAILED call was re-issued (third
    strike).  The mismatch guard steers at round TWO with the model's own
    announced target instead, and a replayed FAILURE is named as a failure
    rather than "already done — result reused".
    """

    class _Sink:
        def __init__(self):
            self.events = []

        def emit(self, record):
            self.events.append(record)

    def _run(self, script, execute=None):
        fake = _ScriptedLLM(script)
        executed = []
        sink = self._Sink()

        async def execute_tool(name, args):
            executed.append((name, args))
            if execute is not None:
                return execute(name, args)
            return f"result-of-{name}"

        runner = ToolLoopRunner(max_iterations=8, trace=sink)
        final_text, messages = _loop_runner_sync(runner, fake, execute_tool)
        return final_text, messages, executed, fake, sink

    def _guard_fires(self, sink):
        from agent_core.llm.tool_loop import GUARD_INTENT_MISMATCH, KIND_GUARD_TRIGGERED

        return [
            e
            for e in sink.events
            if e.get("kind") == KIND_GUARD_TRIGGERED
            and e.get("guard") == GUARD_INTENT_MISMATCH
        ]

    def _note_seen_by_model(self, fake):
        """The steering note is ephemeral (stripped from the returned history at
        run end, like every guard note).  What matters is that the MODEL saw it
        in the round after the drift — so scan the messages passed to the LLM."""
        marker = "your words and your actions disagree"
        for messages, _tools in fake.calls:
            for m in messages:
                if m.get("role") == "user" and marker in str(m.get("content")):
                    return str(m.get("content"))
        return None

    def test_announced_write_but_read_calls_steers_to_write(self):
        final_text, _messages, _executed, fake, sink = self._run(
            [
                (
                    "run",
                    {"command": "git show HEAD:a.py"},
                    "I'll write the test file tests/test_x.py now.",
                ),
                (
                    "run",
                    {"command": "git show HEAD:b.py"},
                    "I'll write the test file now.",
                ),
                (
                    "write",
                    {"path": "tests/test_x.py", "content": "# test"},
                    "Writing it.",
                ),
                "Done.",
            ]
        )
        assert final_text == "Done."
        fires = self._guard_fires(sink)
        assert len(fires) == 1
        # The directive reflects the model's OWN announced target back.
        note = self._note_seen_by_model(fake)
        assert note is not None
        assert "tests/test_x.py" in note
        assert "write" in note
        assert "tests/test_x.py" in fires[0]["note"]

    def test_single_prep_round_does_not_fire(self):
        # "I'll write X after checking Y" — one legitimate read round, then write.
        final_text, _messages, _executed, fake, sink = self._run(
            [
                (
                    "run",
                    {"command": "git show HEAD:a.py"},
                    "I'll write tests/test_x.py after checking a.py.",
                ),
                (
                    "write",
                    {"path": "tests/test_x.py", "content": "# test"},
                    "Writing it.",
                ),
                "Done.",
            ]
        )
        assert final_text == "Done."
        assert self._guard_fires(sink) == []
        assert self._note_seen_by_model(fake) is None

    def test_read_announcement_never_fires(self):
        # "I'll read the section to add a test" — first verb is read, not write.
        final_text, _messages, _executed, fake, sink = self._run(
            [
                (
                    "run",
                    {"command": "git show HEAD:a.py"},
                    "I'll read the section to add a test later.",
                ),
                (
                    "run",
                    {"command": "git show HEAD:b.py"},
                    "I'll read the section to add a test later.",
                ),
                "Done.",
            ]
        )
        assert final_text == "Done."
        assert self._guard_fires(sink) == []
        assert self._note_seen_by_model(fake) is None

    def test_correction_resets_the_streak(self):
        final_text, _messages, _executed, fake, sink = self._run(
            [
                (
                    "run",
                    {"command": "git show HEAD:a.py"},
                    "I'll write tests/test_x.py now.",
                ),
                (
                    "run",
                    {"command": "git show HEAD:b.py"},
                    "I'll write tests/test_x.py now.",
                ),
                (
                    "write",
                    {"path": "tests/test_x.py", "content": "# test"},
                    "Writing it.",
                ),
                (
                    "run",
                    {"command": "git show HEAD:c.py"},
                    "I'll write tests/test_x.py now.",
                ),
                "Done.",
            ]
        )
        assert final_text == "Done."
        # Fired once at round 2; the write reset the streak, so the single
        # drift round after it does not re-fire.
        assert len(self._guard_fires(sink)) == 1
        assert self._note_seen_by_model(fake) is not None

    def test_note_refires_if_drift_continues(self):
        script = [
            (
                "run",
                {"command": f"git show HEAD:{c}.py"},
                "I'll write tests/test_x.py now.",
            )
            for c in "abcd"
        ] + ["Done."]
        final_text, _messages, _executed, fake, sink = self._run(script)
        assert final_text == "Done."
        # Fires at round 2 and again at round 4 (reset after each steer).
        assert len(self._guard_fires(sink)) == 2
        assert self._note_seen_by_model(fake) is not None

    def test_duplicate_failed_call_note_directs_fix(self):
        err = (
            "Traceback (most recent call last):\n"
            "AttributeError: 'CompletedProcess' object has no attribute 'find'\n"
            "[EXIT CODE: 1]"
        )
        cmd = "python broken_script.py"
        final_text, messages, executed, _fake, _sink = self._run(
            [
                ("run", {"command": cmd}, "Checking."),
                ("run", {"command": cmd}, "Checking again."),
                "Final answer.",
            ],
            execute=lambda name, args: err,
        )
        assert final_text == "Final answer."
        tool_notes = [
            str(m.get("content")) for m in messages if m.get("role") == "tool"
        ]
        assert len(tool_notes) == 2
        # Pinned prefix preserved; failure named; corrected call directed.
        assert "NOTE: This exact call has now been executed" in tool_notes[1]
        assert "FAILED" in tool_notes[1]
        assert "CORRECTED" in tool_notes[1]
        # The identical failed call was NOT re-executed.
        assert len(executed) == 1

    def test_successful_duplicate_keeps_generic_note(self):
        final_text, messages, executed, _fake, _sink = self._run(
            [
                ("search", {"query": "alpha"}, "Searching."),
                ("search", {"query": "alpha"}, "Searching again."),
                "Done.",
            ],
            execute=lambda name, args: "search results: alpha",
        )
        assert final_text == "Done."
        tool_notes = [
            str(m.get("content")) for m in messages if m.get("role") == "tool"
        ]
        assert len(tool_notes) == 2
        assert "NOTE: This exact call has now been executed" in tool_notes[1]
        assert "the result is identical" in tool_notes[1]
        assert "Alternatives:" in tool_notes[1]
        assert "FAILED" not in tool_notes[1]
        assert len(executed) == 1

    def test_announced_mutation_helper(self):
        from agent_core.llm.tool_loop import _announced_mutation

        assert _announced_mutation(
            "I'll write the test file tests/test_x.py now."
        ) == ("write", "tests/test_x.py")
        assert _announced_mutation(
            "I'll add a regression test in `tests/test_y.py`."
        ) == ("write", "tests/test_y.py")
        assert _announced_mutation("Let me edit agent.py to fix this.") == (
            "edit",
            "agent.py",
        )
        assert _announced_mutation("Now I'll create the module.") == (
            "write",
            "the file",
        )
        assert _announced_mutation("I\u2019ll write tests/test_z.py.") == (
            "write",
            "tests/test_z.py",
        )
        assert _announced_mutation("I'll write the file now.") == (
            "write",
            "the file",
        )
        # Read-only narration: the first verb is read/check, not a mutation.
        assert _announced_mutation("I'll read the section to add a test.") is None
        assert _announced_mutation("I'll check the existing tests.") is None
        assert _announced_mutation("") is None
