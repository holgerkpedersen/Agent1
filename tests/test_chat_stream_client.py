"""Regression: the page must finish a turn WITHOUT waiting for the socket.

Reported twice: "The prompt session never ends. The end result is not shown
before I do a F5."

Root cause was the server announcing ``Connection: keep-alive`` on an
EOF-delimited body (see ``test_chat_stream_http``).  But the reason it could
freeze the page for good is client-side and was never pinned: ``send()`` read
the body with ``while (true) { await reader.read() }`` and only left the loop
when the reader said EOF.  Every value it needs (answer, tool rows, model) has
already arrived by the time ``event: done`` is parsed, yet the loop asked for
another chunk - which never resolves while the server holds the socket open.
So the turn sat uncommitted with the answer buffered in ``finalAnswer``, and
only an F5 (a fresh page) showed the result.

This test runs the page's REAL ``send()`` against a stream that delivers all
frames and then NEVER signals EOF.  That is strictly harsher than the live
server: if ``send()`` still depended on EOF it would fail here, so the break on
``done`` is what makes it pass.  Rendering helpers are stubbed - the call-row
and markdown behaviour is covered by test_chat_tool_events / _markdown; the
subject here is purely the read loop.

FRAMING: this endpoint does not use real newlines.  It emits the two-character
sequence ``\\n`` and the page splits on exactly that, so the frames below are
built the same way.  Using real newlines here would parse zero frames and the
test would fail for a reason that has nothing to do with the bug.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

#: Harness: the page globals ``send()`` touches, plus a body reader that never
#: reaches EOF.  Note ``\\n`` (backslash + n) is the on-the-wire frame
#: separator, matching the server and ``chat.html``.
_STUBS = r"""
const EFFORT_LABELS = {medium: "medium"};
let reasoningEffort = "medium";
let turnController = null;

const out = {
  toolEvents: [], rendered: null, badge: null, cancelled: false,
  reads: 0, notice: null, busy: [], userEcho: null, error: null,
};

function makeNode(tag) {
  const node = {
    tag: tag, _cls: new Set(), children: [], className: "", textContent: "",
    appendChild(child) { this.children.push(child); return child; },
    querySelector() { return null; },
    insertBefore(n) { this.children.push(n); return n; },
  };
  node.classList = {
    add: (c) => node._cls.add(c),
    remove: (c) => node._cls.delete(c),
    contains: (c) => node._cls.has(c),
  };
  return node;
}

const input = {value: "hello there", focus() {}, trim: () => input.value.trim()};
const elements = {chatInput: input};
function $(id) { return elements[id]; }

function autosize() {}
function closeSlash() {}
function wantsModelList() { return false; }
function addMessage(role, text) { out.userEcho = text; }
function appendMessage() {
  const wrap = makeNode("div");
  const bubble = makeNode("div");
  wrap.appendChild(bubble);
  return {wrap: wrap, bubble: bubble};
}
function setBusy(state) { out.busy.push(state); }
function scrollToLatest() {}
// The live stream follows the transcript tail on every thinking/tool event
// (see test_chat_scroll_follow). send() is what calls it, so the harness
// needs it to exist - and counting the calls is how the follow coverage is
// pinned from here too.
function followTail() { out.follows = (out.follows || 0) + 1; }
function setNetNotice(text) { out.notice = text; }
function setModelBadge(name) { out.badge = name; }
function renderRich(node, markdown) { out.rendered = markdown; }
function applyToolEvent(turn, data) { out.toolEvents.push(data); }
function openModelPanel() {}
function openModelPanelFromCatalog() {}

class AbortController_ { constructor() { this.signal = {}; } }
globalThis.AbortController = AbortController_;

// An answer frame, then the terminator. Frames are separated by REAL newlines,
// matching the server: `json.dumps` renders a newline inside a payload as the
// two characters \n, so a literal \n separator would collide with any
// multi-line answer and truncate it at the first newline.
const FRAMES = [
  'event: tool\ndata: {"phase":"start","tc_id":"c1","action":"reading a.py"}\n\n',
  'event: tool\ndata: {"phase":"end","tc_id":"c1","ok":true,"summary":"a.py"}\n\n',
  'event: answer\ndata: "The answer is 42."\n\n',
  'event: done\ndata: "fake/model"\n\n',
];
const encoder = new TextEncoder();

function bodyOf(frames) {
  let index = 0;
  return {
    getReader() {
      return {
        read() {
          if (index < frames.length) {
            out.reads += 1;
            return Promise.resolve(
              {value: encoder.encode(frames[index++]), done: false}
            );
          }
          // The reported freeze: the server holds the socket open, so this
          // would never settle. Throwing makes a regression a clear error
          // instead of a hung test run.
          throw new Error("EOF never arrives: the loop waited for a close");
        },
        cancel() { out.cancelled = true; },
      };
    },
  };
}

let FRAMES_IN_USE = FRAMES;
globalThis.fetch = async () => (
  {ok: true, status: 200, body: bodyOf(FRAMES_IN_USE)}
);
"""

_DRIVER = r"""
send().then(() => {
  process.stdout.write(JSON.stringify(out));
}).catch((e) => {
  out.error = String(e && e.message);
  process.stdout.write(JSON.stringify(out));
});
"""


def _build_script(frames_js: str | None = None) -> str:
    """Harness + the page's own ``send()`` (async, so the keyword is re-added)."""
    from test_chat_markdown import _extract_functions

    # ``_extract_functions`` cuts at "function send(", dropping the leading
    # "async" - without restoring it the body's awaits would not parse.
    body = _extract_functions(("send",))
    assert "reader.cancel()" in body, "send() no longer cancels the reader"
    script = _STUBS
    if frames_js is not None:
        script = script.replace("let FRAMES_IN_USE = FRAMES;",
                                "let FRAMES_IN_USE = " + frames_js + ";")
    return script + "\nasync " + body + "\n" + _DRIVER


def _run(script: str, tmp_path, name: str) -> dict:
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(NODE), str(path)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@requires_node
def test_the_turn_completes_without_waiting_for_eof(tmp_path) -> None:
    """The answer must render even though the body never ends."""
    out = _run(_build_script(), tmp_path, "send_loop.js")

    # The answer reached the bubble: this is what used to need an F5.
    assert out["rendered"] == "The answer is 42.", out
    # The per-call rows arrived before it.
    assert [e["tc_id"] for e in out["toolEvents"]] == ["c1", "c1"], out
    assert out["badge"] == "fake/model", out
    # It stopped at "done" instead of asking for another chunk...
    assert out["reads"] == 4, out
    # ...and handed the socket back rather than leaving it held.
    assert out["cancelled"] is True, out
    # A finished turn is no longer "thinking".
    assert out["busy"][-1] is False, out
    # And the transport-failure notice is cleared, not raised: a completed turn
    # calls setNetNotice(""), so the assertion is "falsy", not "untouched".
    assert not out["notice"], out
    # The page followed the tail while the turn grew: two tool frames in this
    # stream, so send() must have asked to scroll twice (the thinking branch is
    # covered by test_chat_scroll_follow).
    assert out.get("follows") == 2, out


@requires_node
def test_an_answer_after_the_terminator_is_dropped(tmp_path) -> None:
    """Negative control: the client relies on the server sending answer FIRST.

    The break on ``done`` is what unfreezes the page, which means anything the
    server emits *after* ``done`` can never reach the browser.  This pins that
    coupling from the client side, so a server reordering (answer moved behind
    the terminator) is caught here and not by the user staring at a page with
    call rows and no answer.
    """
    frames = (
        "[\n"
        '  \'event: tool\\ndata: {"phase":"start","tc_id":"c1"}\\n\\n\',\n'
        '  \'event: done\\ndata: "fake/model"\\n\\n\',\n'
        '  \'event: answer\\ndata: "too late"\\n\\n\',\n'
        "]"
    )
    out = _run(_build_script(frames), tmp_path, "send_loop_order.js")

    # "done" came first, so the loop stopped and the late answer was ignored.
    assert out["cancelled"] is True, out
    assert out["reads"] == 2, out
    assert out["rendered"] != "too late", out
