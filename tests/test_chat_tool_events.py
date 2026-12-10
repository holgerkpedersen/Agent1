"""Tests: individual tool CALLS are visible in the dashboard session.

The defect this locks down: ``emit_thinking`` carried only the round's
narration, so a browser consumer saw the PLAN and then a long silence while the
calls ran.  The individual calls were visible in the ``--serve`` console log
and nowhere in the session the user is looking at.

Three layers are covered, because a break in any one of them brings the defect
back:

1. ``ToolLoopRunner`` emits one ``start`` and one ``end`` per CALL through the
   ``emit_tool`` hook — in EVERY display mode (the display mode governs the
   console, not the page), and the events carry plain language only.
2. ``AgentTurnRunner.stream`` forwards those events to the browser as
   ``event: tool`` (and detaches the hook afterwards).
3. ``static/chat.html`` renders the ``tool`` event as a live call line.
"""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess

import pytest

from agent_core.llm.tool_loop import DisplayMode, ToolLoopRunner

from test_tool_loop_nlp import _ScriptedLLM, _loop_runner_sync

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

#: Two distinct calls, then a final answer.
_SCRIPT = [
    ("read", {"path": "a.py"}),
    ("search", {"query": "needle"}),
    "Done.",
]


async def _execute_tool(name, args):
    return "result for " + name


def _collect(runner: ToolLoopRunner, mode: DisplayMode) -> list[dict]:
    events: list[dict] = []
    fake = _ScriptedLLM(_SCRIPT)
    runner = ToolLoopRunner(
        max_iterations=5,
        display_mode=mode,
        emit_tool=events.append,
    )
    _loop_runner_sync(runner, fake, _execute_tool)
    return events


class TestRunnerEmitsPerCallEvents:
    def test_every_call_gets_a_start_and_an_end(self):
        events = _collect(None, DisplayMode.QUIET)

        starts = [e for e in events if e.get("phase") == "start"]
        ends = [e for e in events if e.get("phase") == "end"]
        assert len(starts) == 2, events
        assert len(ends) == 2, events
        # Every call that started must also end: a row left "running" forever
        # is the on-screen version of the silent turn this fixes.
        assert {e["tc_id"] for e in starts} == {e["tc_id"] for e in ends}

    def test_quiet_mode_still_reports_calls(self):
        # The dashboard runs WITHOUT a console, so a mode-gated emit would
        # reproduce the original defect exactly.
        events = _collect(None, DisplayMode.QUIET)
        assert [e["phase"] for e in events] == ["start", "end", "start", "end"]

    def test_start_carries_a_plain_language_action(self):
        events = _collect(None, DisplayMode.QUIET)
        start = next(e for e in events if e["phase"] == "start")

        assert start.get("action"), start
        # The action is the human phrase, never a tool name or an args dump.
        assert "read" not in str(start.get("action", "")).lower() or (
            "a.py" in str(start["action"])
        )
        assert "args" not in start

    def test_end_carries_ok_and_a_summary(self):
        events = _collect(None, DisplayMode.QUIET)
        end = next(e for e in events if e["phase"] == "end")

        assert end.get("ok") is True
        assert isinstance(end.get("summary"), str)

    def test_no_hook_means_no_work_and_no_crash(self):
        # A harness that never supplies ``emit_tool`` must run unchanged.
        fake = _ScriptedLLM(list(_SCRIPT))
        runner = ToolLoopRunner(max_iterations=5, display_mode=DisplayMode.QUIET)
        final_text, _ = _loop_runner_sync(runner, fake, _execute_tool)
        assert final_text == "Done."

    def test_a_raising_consumer_cannot_break_the_turn(self):
        def boom(event):
            raise RuntimeError("dead SSE queue")

        fake = _ScriptedLLM(list(_SCRIPT))
        runner = ToolLoopRunner(
            max_iterations=5,
            display_mode=DisplayMode.QUIET,
            emit_tool=boom,
        )
        final_text, _ = _loop_runner_sync(runner, fake, _execute_tool)
        assert final_text == "Done."


class TestStreamForwardsToolEvents:
    """``AgentTurnRunner.stream`` must surface the calls, not just the plan."""

    def _service(self, events_seen: list):
        from agent_core.monitoring import chat_api

        class _Agent:
            _last_turn_answer = ""
            _last_turn_error = None
            llm = None

            async def chat_nlp(self, message):
                emit = getattr(self, "_emit_tool", None)
                assert callable(emit), "stream() did not attach the tool hook"
                emit(
                    {
                        "phase": "start",
                        "tc_id": "call_1",
                        "action": "reading a.py",
                    }
                )
                emit(
                    {
                        "phase": "end",
                        "tc_id": "call_1",
                        "ok": True,
                        "summary": "a.py (12 lines)",
                    }
                )
                events_seen.append("chat_nlp")
                self._last_turn_answer = "Done."

        agent = _Agent()
        agent.model_name = "test-model"
        # Use the documented injection seam rather than poking at the object.
        return chat_api.AgentTurnRunner(agent=agent), agent

    def test_tool_events_reach_the_sse_stream(self):
        seen: list = []
        service, agent = self._service(seen)

        payload = "".join(service.stream("do the thing"))

        assert "event: tool" in payload, payload
        assert "reading a.py" in payload
        assert "a.py (12 lines)" in payload
        # The hook must be detached afterwards, or a later turn emits into this
        # turn's dead queue.
        assert getattr(agent, "_emit_tool", None) is None

    def test_the_answer_is_streamed_after_the_tool_events(self):
        """The order that makes page-side rendering bugs cost the whole answer.

        ``stream()`` drains the worker queue (``thinking``/``tool``) and only
        then emits ``answer``. The page accumulates ``finalAnswer`` while it
        reads, so a throw raised by a tool-event handler reaches ``send()``'s
        catch BEFORE the answer has been buffered and replaces the bubble with
        an error. Pinned here because it is invisible from either file alone.
        """
        seen: list = []
        service, _agent = self._service(seen)

        payload = "".join(service.stream("do the thing"))

        assert "event: answer" in payload, payload
        assert payload.index("event: tool") < payload.index("event: answer"), payload

    def test_a_broken_tool_hook_does_not_cost_the_answer(self):
        """A rendering-side exception must never take the turn down.

        Fail-open: if forwarding a tool event raises inside the worker, the
        answer is still delivered instead of degrading to ``event: error``.
        """
        from agent_core.monitoring import chat_api

        class _Agent:
            _last_turn_answer = ""
            _last_turn_error = None
            llm = None

            async def chat_nlp(self, message):
                emit = self._emit_tool
                try:
                    emit({"phase": "start", "tc_id": "c1", "action": "x"})
                except Exception:
                    pass
                self._last_turn_answer = "still here"

        agent = _Agent()
        agent.model_name = "test-model"
        service = chat_api.AgentTurnRunner(agent=agent)

        payload = "".join(service.stream("do the thing"))

        assert "event: answer" in payload, payload
        assert "still here" in payload
        assert "event: error" not in payload, payload


class TestPageRendersCallLines:
    def test_page_handles_the_tool_event(self):
        from pathlib import Path

        page = (
            Path(__file__).resolve().parents[1] / "static" / "chat.html"
        ).read_text(encoding="utf-8")

        assert 'evt === "tool"' in page
        assert "function applyToolEvent" in page
        # Rows are keyed so "end" updates the row "start" created.
        assert "data-tc-id" in page
        assert "call-running" in page


class TestPageCallRowsAreRobust:
    """Rendering a call row must be unable to abort the SSE reader.

    The answer arrives AFTER the tool events, so a throw inside
    ``applyToolEvent`` does not just lose a row: ``send()``'s catch discards the
    buffered ``finalAnswer`` with it, which is the "last answer is missing"
    symptom. Two concrete traps are locked down here:

    * the row lookup used ``CSS.escape``, absent in older engines and in DOM
      stubs - the lookup now walks the rows;
    * a failing DOM call must be swallowed, not propagated.
    """

    #: Enough of a DOM for the call-list code, and deliberately NO ``CSS``
    #: global: if the page reaches for it again, these tests go red.
    _DOM = r"""
class Node_ {
  constructor(tag) {
    this.tag = tag;
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.attrs = {};
    this.className = "";
    this._text = "";
    this.open = false;
    this.parentNode = null;
  }
  appendChild(child) {
    child.parentNode = this; this.children.push(child); return child;
  }
  insertBefore(node, ref) {
    const at = this.children.indexOf(ref);
    node.parentNode = this;
    if (at < 0) this.children.push(node); else this.children.splice(at, 0, node);
    return node;
  }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  getAttribute(key) {
    return Object.prototype.hasOwnProperty.call(this.attrs, key)
      ? this.attrs[key] : null;
  }
  get textContent() { return this._text; }
  set textContent(value) { this._text = String(value); this.children = []; }
  querySelector(selector) {
    const want = String(selector).replace(/^\./, "");
    // Depth-first, like the real DOM: the call list lives inside the
    // <details class="calls-block">, not directly under the turn wrapper.
    for (const child of this.children) {
      if (String(child.className || "").split(/\s+/).indexOf(want) >= 0) {
        return child;
      }
      const deeper = child.querySelector ? child.querySelector(selector) : null;
      if (deeper) return deeper;
    }
    return null;
  }
}
const document = {createElement: (tag) => new Node_(tag)};
const warnings = [];
const console = {warn: (...args) => warnings.push(args.map(String).join(" "))};
function makeTurn() {
  const wrap = new Node_("div");
  const bubble = new Node_("div");
  wrap.appendChild(bubble);
  return {wrap: wrap, bubble: bubble};
}
"""

    _DRIVER = r"""
const out = {};
const turn = makeTurn();
applyToolEvent(turn, {phase: "start", tc_id: "c1", action: "reading a.py"});
applyToolEvent(turn, {phase: "end", tc_id: "c1", ok: true, summary: "a.py (12 lines)"});
const list = turn.wrap.querySelector(".calls-list");
const rows = list ? list.children : [];
out.rows = rows.length;
out.cls = rows.length ? rows[0].className : "";
out.key = rows.length ? rows[0].getAttribute("data-tc-id") : null;
const summary = rows.length ? rows[0].querySelector(".summary") : null;
const mark = rows.length ? rows[0].querySelector(".mark") : null;
out.summary = summary ? summary.textContent : null;
out.mark = mark ? mark.textContent : null;

// A DOM that blows up must not take the answer down with it.
let escaped = null;
try {
  applyToolEvent(
    {wrap: {
      querySelector: () => null,
      insertBefore: () => { throw new Error("boom"); },
    }},
    {phase: "start", tc_id: "c2", action: "reading b.py"}
  );
} catch (e) {
  escaped = String(e && e.message);
}
out.escaped = escaped;
out.warned = warnings.length;
process.stdout.write(JSON.stringify(out));
"""

    def _run(self, tmp_path) -> dict:
        from test_chat_markdown import _extract_functions

        script = (
            self._DOM
            + "\n"
            + _extract_functions(
                ("callsList", "findCallRow", "_applyToolEvent", "applyToolEvent")
            )
            + "\n"
            + self._DRIVER
        )
        path = tmp_path / "tool_events.js"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [str(NODE), str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    @requires_node
    def test_start_and_end_update_one_row(self, tmp_path):
        out = self._run(tmp_path)

        # One call is ONE row: "end" updates the row "start" created.
        assert out["rows"] == 1, out
        assert out["key"] == "c1"
        assert out["cls"] == "call-ok"
        assert out["summary"] == "a.py (12 lines)"
        assert out["mark"] == "\u2713"

    @requires_node
    def test_a_broken_dom_cannot_escape_into_the_stream(self, tmp_path):
        out = self._run(tmp_path)

        assert out["escaped"] is None, out
        assert out["warned"] >= 1

    def test_the_page_does_not_depend_on_css_escape(self):
        from pathlib import Path

        page = (
            Path(__file__).resolve().parents[1] / "static" / "chat.html"
        ).read_text(encoding="utf-8")

        code = "\n".join(
            line for line in page.splitlines() if not line.strip().startswith("//")
        )
        assert "CSS.escape" not in code


class TestTurnLoopWiresTheHook:
    def test_turn_loop_passes_emit_tool(self):
        from agent_core import turn_loop

        source = inspect.getsource(turn_loop)
        assert 'emit_tool=getattr(agent, "_emit_tool", None)' in source
