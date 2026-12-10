"""Tests for the small-model shell-command *intent* summariser.

A `run` call whose command falls outside the few families `_run_purpose`
recognizes used to leave INTENT/QUIET/NORMAL printing the generic
``to execute (command)`` — a scaffolding line that says nothing about WHY the
command runs.  The summariser asks the dedicated small model (the Jev model,
``single=True``) for one plain-language sentence and the display uses it.

These tests pin the contract at the REAL code path:

* ``clean_intent_reply`` — reply hygiene (provider errors, leaked tool syntax,
  quotes/preamble, command echo, length cap);
* ``IntentSummarizer`` — caching, timeouts and every failure being fail-open;
* ``ToolLoopRunner._command_intents`` — one summary per planned command, only
  ``run`` calls, and no crash when the callback raises;
* the three printers — the sentence replaces the generic phrase on screen.
"""

import asyncio
import json

from agent_core.llm.intent_summary import (
    MAX_INTENT_CHARS,
    IntentSummarizer,
    clean_intent_reply,
)
from agent_core.llm.tool_loop import (
    DisplayMode,
    ToolLoopRunner,
    _normal_action_phrase,
    _planned_command,
    _print_normal_round,
)
from agent_core.llm.tool_reply import parse_tool_reply

#: A command no heuristic family recognizes — exactly the case that used to
#: print the generic "to execute (command)" scaffolding line.
OBSCURE = "python -m mypy agent_core --ignore-missing-imports"
SENTENCE = "to type-check the package and catch broken interfaces"


def _run_call(command, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "run", "arguments": json.dumps({"command": command})},
    }


def _run_loop(script, execute_tool, *, display_mode="normal", **run_kwargs):
    """Drive the REAL ToolLoopRunner with a scripted LLM and execute callback."""
    script = list(script)

    async def llm_chat_fn(messages, tools):
        step = script.pop(0)
        if isinstance(step, list):
            return parse_tool_reply(
                json.dumps(
                    {"role": "assistant", "content": "", "tool_calls": step}
                ),
                messages,
                repair_arguments=lambda *a, **k: None,
            )
        return parse_tool_reply(
            json.dumps({"role": "assistant", "content": step}),
            messages,
            repair_arguments=lambda *a, **k: None,
        )

    runner = ToolLoopRunner(max_iterations=5, display_mode=display_mode)
    return asyncio.run(
        runner.run(
            messages=[{"role": "user", "content": "do the thing"}],
            llm_chat_fn=llm_chat_fn,
            execute_tool_fn=execute_tool,
            tools=[],
            **run_kwargs,
        )
    )


class _Provider:
    """Fake small-model provider: records calls, answers via a callable."""

    def __init__(self, answer):
        self.answer = answer
        self.seen = []

    async def chat(self, messages, **kwargs):
        self.seen.append(messages)
        if callable(self.answer):
            reply = self.answer(messages)
            if isinstance(reply, BaseException):
                raise reply
            return reply
        return self.answer


# ---------------------------------------------------------------------------
# clean_intent_reply
# ---------------------------------------------------------------------------


class TestCleanIntentReply:
    def test_keeps_a_plain_sentence(self):
        reply = clean_intent_reply("Type-check the package.")
        assert reply == "Type-check the package."

    def test_strips_quotes_and_leading_filler(self):
        raw = "  The intent is: 'Run the test suite to verify the fix.'  "
        assert clean_intent_reply(raw) == "Run the test suite to verify the fix."

    def test_keeps_only_the_first_line(self):
        raw = "Lint the changed files.\nAlso this second paragraph is noise."
        assert clean_intent_reply(raw) == "Lint the changed files."

    def test_collapses_internal_whitespace(self):
        assert clean_intent_reply("Run   the\ttests.") == "Run the tests."

    def test_provider_error_is_empty(self):
        assert clean_intent_reply("[Error: connection refused]") == ""
        assert clean_intent_reply("[LM Studio] model not loaded") == ""

    def test_leaked_tool_syntax_is_empty(self):
        assert clean_intent_reply('<|tool_call>{"name": "run"}') == ""
        assert clean_intent_reply("assistant: do the thing") == ""

    def test_non_string_and_blank_are_empty(self):
        assert clean_intent_reply(None) == ""
        assert clean_intent_reply(42) == ""
        assert clean_intent_reply("   \n\t ") == ""

    def test_command_echo_is_empty(self):
        # Repeating the command adds nothing over the heuristic phrase.
        assert clean_intent_reply("pytest tests/test_x.py -q") == ""
        assert clean_intent_reply("git status") == ""

    def test_long_reply_is_capped(self):
        out = clean_intent_reply("x " * 400)
        assert len(out) <= MAX_INTENT_CHARS
        assert out.endswith("...")


# ---------------------------------------------------------------------------
# IntentSummarizer
# ---------------------------------------------------------------------------


class TestIntentSummarizer:
    def test_returns_the_cleaned_sentence(self):
        summarizer = IntentSummarizer(_Provider("'Check the types.'"))
        assert asyncio.run(summarizer(OBSCURE)) == "Check the types."

    def test_same_command_is_asked_once(self):
        provider = _Provider("Check the types.")
        summarizer = IntentSummarizer(provider)
        first = asyncio.run(summarizer(OBSCURE))
        second = asyncio.run(summarizer(OBSCURE))
        assert first == second == "Check the types."
        assert len(provider.seen) == 1, "second call must come from the cache"

    def test_blank_command_never_calls_the_model(self):
        provider = _Provider("Check the types.")
        assert asyncio.run(IntentSummarizer(provider)("   ")) == ""
        assert provider.seen == []

    def test_provider_exception_is_fail_open(self):
        summarizer = IntentSummarizer(_Provider(RuntimeError("boom")))
        assert asyncio.run(summarizer(OBSCURE)) == ""

    def test_timeout_is_fail_open(self):
        async def slow(_messages):
            await asyncio.sleep(5)
            return "never"

        summarizer = IntentSummarizer(_Provider(lambda _m: None), timeout=0.01)

        async def chat(messages, **kwargs):
            return await slow(messages)

        summarizer._provider.chat = chat  # type: ignore[method-assign]
        assert asyncio.run(summarizer(OBSCURE)) == ""

    def test_long_command_is_truncated_before_the_model(self):
        provider = _Provider("Check the types.")
        asyncio.run(IntentSummarizer(provider)("git log " + "x" * 5000))
        sent = provider.seen[0][-1]["content"]
        assert len(sent) < 5000


# ---------------------------------------------------------------------------
# ToolLoopRunner._command_intents
# ---------------------------------------------------------------------------


class TestCommandIntents:
    def test_maps_each_run_command_to_its_sentence(self):
        calls = [_run_call(OBSCURE)]
        runner = ToolLoopRunner(max_iterations=1)

        async def summarise(command):
            assert command == _planned_command({"command": OBSCURE})
            return SENTENCE

        runner._command_summary_fn = summarise  # type: ignore[assignment]
        assert asyncio.run(runner._command_intents(calls)) == {
            _planned_command({"command": OBSCURE}): SENTENCE
        }

    def test_no_callback_yields_empty_mapping(self):
        runner = ToolLoopRunner(max_iterations=1)
        assert asyncio.run(runner._command_intents([_run_call(OBSCURE)])) == {}

    def test_non_run_calls_are_ignored(self):
        runner = ToolLoopRunner(max_iterations=1)
        asked = []

        async def summarise(command):
            asked.append(command)
            return SENTENCE

        runner._command_summary_fn = summarise  # type: ignore[assignment]
        read_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"path": "a.py"})},
        }
        assert asyncio.run(runner._command_intents([read_call])) == {}
        assert asked == []

    def test_duplicate_commands_are_asked_once(self):
        runner = ToolLoopRunner(max_iterations=1)
        asked = []

        async def summarise(command):
            asked.append(command)
            return SENTENCE

        runner._command_summary_fn = summarise  # type: ignore[assignment]
        calls = [_run_call(OBSCURE, "call_1"), _run_call(OBSCURE, "call_2")]
        out = asyncio.run(runner._command_intents(calls))
        assert list(out.values()) == [SENTENCE]
        assert len(asked) == 1

    def test_raising_callback_is_fail_open(self):
        runner = ToolLoopRunner(max_iterations=1)

        async def summarise(_command):
            raise RuntimeError("provider down")

        runner._command_summary_fn = summarise  # type: ignore[assignment]
        assert asyncio.run(runner._command_intents([_run_call(OBSCURE)])) == {}

    def test_empty_answer_drops_the_entry(self):
        runner = ToolLoopRunner(max_iterations=1)

        async def summarise(_command):
            return ""

        runner._command_summary_fn = summarise  # type: ignore[assignment]
        assert asyncio.run(runner._command_intents([_run_call(OBSCURE)])) == {}


# ---------------------------------------------------------------------------
# The screen: the sentence replaces the generic phrase
# ---------------------------------------------------------------------------


class TestDisplayUsesTheIntent:
    def test_normal_action_phrase_is_generic_without_a_summary(self):
        # Baseline: what the user saw before the summariser existed.
        phrase = _normal_action_phrase("run", {"command": OBSCURE})
        assert phrase.startswith("running ")
        assert SENTENCE not in phrase

    def test_normal_round_prints_the_sentence(self, capsys):
        _print_normal_round(
            "Checking the package types.",
            [_run_call(OBSCURE)],
            {_planned_command({"command": OBSCURE}): SENTENCE},
        )
        out = capsys.readouterr().out
        assert SENTENCE in out
        # The raw one-liner must not leak onto the action row.
        assert "mypy" not in out

    def test_normal_round_falls_back_without_a_summary(self, capsys):
        _print_normal_round("Checking the package types.", [_run_call(OBSCURE)])
        out = capsys.readouterr().out
        assert "running" in out
        assert SENTENCE not in out

    def test_quiet_mode_and_normal_mode_end_to_end(self, capsys):
        """The REAL runner path: callback -> _command_intents -> printer."""
        seen = []

        async def summarise(command):
            seen.append(command)
            return SENTENCE

        async def execute_tool(name, args):
            return "ok"

        for mode in ("normal", "quiet"):
            capsys.readouterr()
            _run_loop(
                [[_run_call(OBSCURE)], "all done"],
                execute_tool,
                display_mode=mode,
                command_summary_fn=summarise,
            )
            out = capsys.readouterr().out
            assert SENTENCE in out, f"{mode} display lost the intent sentence"
        assert seen, "the summariser was never called by the real loop"

    def test_runner_without_callback_still_renders(self, capsys):
        """No summariser (no Jev model configured) must not break a turn."""

        async def execute_tool(name, args):
            return "ok"

        _run_loop([[ _run_call(OBSCURE)], "all done"], execute_tool)
        out = capsys.readouterr().out
        assert "running" in out
        assert SENTENCE not in out


def test_display_mode_enum_still_exposes_the_three_transcripts():
    """Guard: the printers above are wired to these modes."""
    assert DisplayMode.NORMAL and DisplayMode.INTENT and DisplayMode.QUIET


class TestEveryCallIsVisibleInTheSession:
    """Each individual call must show up in the SESSION, not only in --serve.

    A parallel batch used to print one round announcement plus one event per
    call that only reached the ``--serve`` consumer (``_emit_tool``); inside
    the interactive transcript the user saw the plan once and a merged set of
    evidence rows, so the individual calls were invisible.  These tests drive
    the REAL runner and require one line per call in what the SESSION prints.
    """

    @staticmethod
    def _two_calls():
        return [
            {
                "id": "call_a",
                "type": "function",
                "function": {
                    "name": "read",
                    "arguments": json.dumps({"path": "alpha.py"}),
                },
            },
            {
                "id": "call_b",
                "type": "function",
                "function": {
                    "name": "read",
                    "arguments": json.dumps({"path": "beta.py"}),
                },
            },
        ]

    @staticmethod
    async def _execute(name, args):
        return f"contents of {args.get('path')}"

    def test_normal_prints_one_evidence_row_per_call(self, capsys):
        _run_loop(
            [self._two_calls(), "both files read"],
            self._execute,
            display_mode="normal",
        )
        out = capsys.readouterr().out
        # Each call's own result is on screen — not just the round plan.
        assert "alpha.py" in out, "call A was invisible in the session"
        assert "beta.py" in out, "call B was invisible in the session"

    def test_intent_prints_one_result_line_per_call(self, capsys):
        _run_loop(
            [self._two_calls(), "both files read"],
            self._execute,
            display_mode="intent",
        )
        out = capsys.readouterr().out
        assert out.count("[result]") >= 2, (
            "INTENT collapsed a 2-call batch into fewer result lines"
        )
        assert "alpha.py" in out and "beta.py" in out
