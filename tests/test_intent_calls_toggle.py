"""Tests for per-call visibility INSIDE the INTENT transcript.

INTENT is human language only: it states what the agent intends and WHY, and
never which tool implements it (``tests/test_tool_loop_nlp.py`` pins that the
``[tool]`` echo is absent).  That leaves the user unable to see WHICH call ran
when the outcome surprises them, so this adds an OPT-IN ``[tool]`` line:

* default OFF — the INTENT transcript is byte-for-byte unchanged;
* ``display intent --calls`` / ``AGENT_INTENT_CALLS=1`` — one
  ``[tool] name(args)`` line per planned call, BELOW that call's
  ``intent:``/``why:`` lines, so the human block is kept, never replaced.

Everything here runs the REAL code path: the printer, the ``ToolLoopRunner``
constructor (settings fallback included), the settings loader, and the
``display`` REPL command.
"""

import asyncio
import json

import pytest

from agent_core.commands.display_cmd import DisplayCommand
from agent_core.llm.tool_loop import ToolLoopRunner, _print_intent
from agent_core.llm.tool_reply import parse_tool_reply


def _read_call(path="a.py", call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "read", "arguments": json.dumps({"path": path})},
    }


def _write_call(call_id="call_1", content_len=200):
    """A call whose argument value exceeds ``_fmt_args``' 60-char cap."""
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "write",
            "arguments": json.dumps(
                {"path": "notes.md", "content": "x" * content_len}
            ),
        },
    }


def _run_loop(script, execute_tool, **runner_kwargs):
    """Drive the real ToolLoopRunner with a scripted LLM and executor."""
    script = list(script)

    async def llm_chat_fn(messages, tools):
        step = script.pop(0)
        if isinstance(step, list):
            return parse_tool_reply(
                json.dumps({"role": "assistant", "content": "", "tool_calls": step}),
                messages,
                repair_arguments=lambda *a, **k: None,
            )
        return parse_tool_reply(
            json.dumps({"role": "assistant", "content": step}),
            messages,
            repair_arguments=lambda *a, **k: None,
        )

    runner = ToolLoopRunner(max_iterations=5, **runner_kwargs)
    return asyncio.run(
        runner.run(
            messages=[{"role": "user", "content": "do the thing"}],
            llm_chat_fn=llm_chat_fn,
            execute_tool_fn=execute_tool,
            tools=[],
        )
    )


# --------------------------------------------------------------------------
# The printer itself
# --------------------------------------------------------------------------


def test_show_calls_false_keeps_the_transcript_human_only(capsys):
    """Default: no ``[tool]`` line, exactly as before the toggle existed."""
    _print_intent(0, "", [_read_call()], show_calls=False)

    out = capsys.readouterr().out
    assert "[intent 1]" in out
    assert "intent: to inspect a.py" in out
    assert "why: to inspect a.py" in out
    assert "[tool]" not in out
    assert "read(path=a.py)" not in out


def test_show_calls_true_adds_one_tool_line_and_keeps_the_human_block(capsys):
    """Opt-in: the call is visible, the intent sentence is still there."""
    _print_intent(0, "Reading the file to check its structure.", [_read_call()],
                  show_calls=True)

    out = capsys.readouterr().out
    assert "Reading the file to check its structure." in out
    assert "intent: to inspect a.py" in out
    assert "why: to inspect a.py" in out
    assert "[tool]" in out
    assert "read(path=a.py)" in out
    # The call line sits UNDER the human lines for that call.
    assert out.index("why: to inspect a.py") < out.index("[tool]")


def test_show_calls_true_renders_arguments_in_full(capsys):
    """A half-shown argument tells the user nothing about what actually ran."""
    _print_intent(0, "", [_write_call(content_len=200)], show_calls=True)

    out = capsys.readouterr().out
    assert "[tool]" in out
    assert "x" * 200 in out  # not truncated at the 60-char _fmt_args cap


def test_show_calls_true_prints_one_line_per_planned_call(capsys):
    """A parallel batch gets one ``[tool]`` line per call, none merged."""
    calls = [_read_call("a.py", "c1"), _read_call("b.py", "c2")]
    _print_intent(0, "", calls, show_calls=True)

    out = capsys.readouterr().out
    assert out.count("[tool]") == 2
    assert "read(path=a.py)" in out and "read(path=b.py)" in out


# --------------------------------------------------------------------------
# The runner: wiring + the persisted-settings fallback
# --------------------------------------------------------------------------


def test_runner_default_prints_no_tool_line(capsys, monkeypatch):
    """A default runner (toggle OFF) keeps INTENT's promise."""
    monkeypatch.delenv("AGENT_INTENT_CALLS", raising=False)

    async def execute_tool(name, args):
        return "ok"

    _run_loop([[_read_call()], "Answer."], execute_tool,
              display_mode="intent", intent_show_calls=False)

    out = capsys.readouterr().out
    assert "intent: to inspect a.py" in out
    assert "[tool]" not in out


def test_runner_shows_the_call_when_the_toggle_is_enabled(capsys):
    """``display intent --calls`` -> the executed call appears on screen."""

    async def execute_tool(name, args):
        return "ok"

    _run_loop([[_read_call()], "Answer."], execute_tool,
              display_mode="intent", intent_show_calls=True)

    out = capsys.readouterr().out
    assert "[intent 1]" in out
    assert "[tool]" in out
    assert "read(path=a.py)" in out
    # Intent-first ordering survives: the block is announced before the call.
    assert out.index("[intent 1]") < out.index("[tool]")


def test_runner_falls_back_to_the_persisted_setting(capsys, monkeypatch):
    """``intent_show_calls=None`` reads ``AGENT_INTENT_CALLS`` from .env/env."""
    monkeypatch.setenv("AGENT_INTENT_CALLS", "1")

    async def execute_tool(name, args):
        return "ok"

    _run_loop([[_read_call()], "Answer."], execute_tool, display_mode="intent")

    out = capsys.readouterr().out
    assert "[tool]" in out

    # And the attribute agrees with what was printed.
    monkeypatch.setenv("AGENT_INTENT_CALLS", "0")
    runner = ToolLoopRunner(max_iterations=1, display_mode="intent")
    assert runner.intent_show_calls is False


def test_runner_toggle_is_false_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_INTENT_CALLS", raising=False)
    runner = ToolLoopRunner(max_iterations=1, display_mode="intent")
    assert runner.intent_show_calls is False


# --------------------------------------------------------------------------
# Settings: AGENT_INTENT_CALLS resolution
# --------------------------------------------------------------------------


def test_settings_reads_the_toggle_from_the_environment(monkeypatch):
    from agent_core.config import load_agent_settings

    monkeypatch.setenv("AGENT_INTENT_CALLS", "yes")
    assert load_agent_settings().intent_show_calls is True
    monkeypatch.setenv("AGENT_INTENT_CALLS", "0")
    assert load_agent_settings().intent_show_calls is False


def test_settings_reads_the_toggle_from_the_env_file(tmp_path, monkeypatch):
    from agent_core.config import load_agent_settings

    monkeypatch.delenv("AGENT_INTENT_CALLS", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_INTENT_CALLS=1\n", encoding="utf-8")

    assert load_agent_settings(env_path=env_file).intent_show_calls is True


def test_settings_default_is_off(monkeypatch):
    from agent_core.config import load_agent_settings

    monkeypatch.delenv("AGENT_INTENT_CALLS", raising=False)
    # No .env in the isolated cwd (conftest chdir's into a temp dir).
    assert load_agent_settings().intent_show_calls is False


# --------------------------------------------------------------------------
# The `display` REPL command
# --------------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Isolated cwd; no inherited display/intent env vars."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_DISPLAY_MODE", raising=False)
    monkeypatch.delenv("AGENT_INTENT_CALLS", raising=False)
    return tmp_path


def _display(args):
    return asyncio.run(DisplayCommand().execute(args, agent=None))


def test_display_intent_calls_persists_both_keys(sandbox, capsys):
    assert _display(["intent", "--calls"]) is True
    out = capsys.readouterr().out
    assert "Display mode set to 'intent'" in out
    assert "Intent call lines turned on" in out

    text = (sandbox / ".env").read_text(encoding="utf-8")
    assert "AGENT_DISPLAY_MODE=intent" in text
    assert "AGENT_INTENT_CALLS=1" in text


def test_display_no_calls_turns_it_back_off(sandbox):
    assert _display(["intent", "--calls"]) is True
    assert _display(["intent", "--no-calls"]) is True

    lines = (sandbox / ".env").read_text(encoding="utf-8").splitlines()
    assert lines.count("AGENT_INTENT_CALLS=1") == 0
    assert lines.count("AGENT_INTENT_CALLS=0") == 1
    assert lines.count("AGENT_DISPLAY_MODE=intent") == 1


def test_display_bare_calls_flag_toggles_without_changing_the_mode(sandbox):
    assert _display(["quiet"]) is True
    assert _display(["--calls"]) is True

    lines = (sandbox / ".env").read_text(encoding="utf-8").splitlines()
    assert "AGENT_DISPLAY_MODE=quiet" in lines  # mode untouched
    assert lines.count("AGENT_INTENT_CALLS=1") == 1


def test_display_no_args_reports_the_calls_state(sandbox, capsys):
    assert _display(["intent", "--calls"]) is True
    capsys.readouterr()

    assert _display([]) is True
    out = capsys.readouterr().out
    assert "Display mode is 'intent'." in out
    assert "Intent calls are on" in out


def test_display_help_text_mentions_calls():
    help_text = DisplayCommand().help_text
    assert "--calls" in help_text


def test_display_unknown_mode_writes_nothing(sandbox, capsys):
    assert _display(["bogus", "--calls"]) is False
    out = capsys.readouterr().out
    assert "Unknown mode 'bogus'" in out
    assert not (sandbox / ".env").exists()
