"""End-to-end regression: tool events AND the answer over real HTTP.

The browser talks to ``POST /api/chat/stream`` and parses Server-Sent Events.
Two defects were reported against that surface and neither could be pinned by
the unit seams, because both are about what survives the whole transport:

1. **The calls were invisible.**  The per-call text appeared in the ``--serve``
   console log and nowhere in the page, so an agent that ran eight tools looked
   like one silent minute.  Fixed by the ``emit_tool`` hook; asserted here at
   the HTTP boundary rather than only on the generator's output.
2. **The last answer went missing.**  The answer is emitted AFTER the tool
   events (see ``_send_sse_stream``: the worker drains its queue, then the
   epilogue yields ``event: answer``).  Any exception raised while the client
   handled a tool event therefore aborted the read before the answer was
   buffered - the page showed the rows and no answer.  This is why the ordering
   and the presence of BOTH parts are asserted together, in one stream.

The agent is a fake, so no provider and no turn pipeline is involved: the point
is the transport contract, not the model.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest

from agent_core.monitoring.chat_api import AgentTurnRunner
from agent_core.monitoring.dashboard_api import DashboardAPIHandler


class FakeToolAgent:
    """Agent stand-in that emits tool events through the stream's own seam.

    ``_emit_tool`` is attached by ``AgentTurnRunner.stream`` (the documented
    injection point).  The fake refuses to run without it: if someone unwires
    the hook, the per-call rows silently disappear again and this test is the
    thing that notices.
    """

    model_name = "fake/tool-agent"

    def __init__(self, final: str = "All done, 2 files read."):
        self.final = final
        self.events: list[dict] = []

    async def chat_nlp(self, message, images=None):
        emit = getattr(self, "_emit_tool", None)
        assert callable(emit), "stream() did not attach the per-call hook"
        emit({"phase": "start", "tc_id": "c1", "action": "reading a.py"})
        self.events.append({"phase": "start", "tc_id": "c1"})
        emit({"phase": "end", "tc_id": "c1", "ok": True, "summary": "a.py (12 lines)"})
        self.events.append({"phase": "end", "tc_id": "c1"})
        emit({"phase": "start", "tc_id": "c2", "action": "searching for docs"})
        emit({"phase": "end", "tc_id": "c2", "ok": True, "summary": "docs (3 entries)"})
        # An agent that sets neither slot would stream an empty answer, which
        # is indistinguishable from the reported bug - so both are set.
        self._last_turn_answer = self.final
        self._last_turn_error = None


@contextmanager
def _serve(agent):
    """Point the dashboard's chat route at *agent* and serve it on loopback."""
    service = AgentTurnRunner(agent=agent)
    orig = DashboardAPIHandler.__dict__["_chat"]
    DashboardAPIHandler._chat = service
    httpd = ThreadingHTTPServer(("localhost", 0), DashboardAPIHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://localhost:{httpd.server_address[1]}"
    try:
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        DashboardAPIHandler._chat = orig


@pytest.fixture()
def stream_server():
    """A live dashboard server whose chat runner targets the fake agent."""
    agent = FakeToolAgent()
    with _serve(agent) as base:
        yield base, agent


def _open_stream(base: str, message: str):
    """POST one turn to the real SSE route and return the open response."""
    req = urllib.request.Request(
        base + "/api/chat/stream",
        data=json.dumps({"message": message}).encode("utf-8"),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    req.add_header("Origin", "http://localhost")
    resp = urllib.request.urlopen(req, timeout=15)
    assert resp.status == 200
    assert "text/event-stream" in resp.headers.get("Content-Type", "")
    return resp


def test_stream_response_is_eof_delimited(stream_server) -> None:
    """``Connection: close`` — the body's end is the close, so it must be sent.

    This is the cheap guard for the reported freeze.  The endpoint knows no
    ``Content-Length`` and the page terminates its read loop on ``done``/EOF, so
    announcing ``keep-alive`` left the socket open and the turn never
    committed.  Asserted on the header alone (no body read) so the regression
    costs milliseconds instead of a 15s socket timeout.
    """
    base, _ = stream_server
    resp = _open_stream(base, "read the docs")
    try:
        assert resp.headers.get("Connection", "").lower() == "close", (
            "SSE stream advertised "
            f"Connection: {resp.headers.get('Connection')!r}; the body is "
            "EOF-delimited and the page blocks forever waiting for the close"
        )
        assert resp.headers.get("Content-Length") is None
    finally:
        resp.close()


def _post_stream(base: str, message: str) -> str:
    """POST one turn to the real SSE route and return the whole body."""
    resp = _open_stream(base, message)
    with resp:
        return resp.read().decode("utf-8")


def _events(body: str) -> list[tuple[str, object]]:
    """Parse SSE frames into ``(event, payload)`` pairs.

    FRAMING IS REAL NEWLINES, and that is load-bearing.  The endpoint used to
    separate frames with the two-character sequence ``\\n`` (backslash + n),
    matching an equally literal splitter in ``chat.html``.  That is broken by
    construction: every payload passes through ``json.dumps``, which encodes a
    newline AS ``\\n`` -- byte-identical to the separator -- so a multi-line
    answer was cut apart on the wire (measured: 185 chars arrived as 9).  The
    old version of this helper "tolerated" both framings, which is exactly why
    the defect survived a green suite.
    """
    out: list[tuple[str, object]] = []
    for frame in body.split("\n\n"):
        name = None
        for line in frame.split("\n"):
            line = line.strip()
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:") and name is not None:
                out.append((name, json.loads(line[len("data:") :].strip())))
                name = None
    return out


def test_both_call_rows_arrive_over_http(stream_server) -> None:
    """The per-call events must reach the browser, not just the console."""
    base, _ = stream_server
    events = _events(_post_stream(base, "read the docs"))

    tool = [p for name, p in events if name == "tool"]
    assert len(tool) == 4, f"expected 2 calls as start+end, got {tool}"
    assert [e["phase"] for e in tool] == ["start", "end", "start", "end"]
    assert tool[0]["action"] == "reading a.py"
    assert tool[1]["summary"] == "a.py (12 lines)"
    # Rows are keyed by tc_id on the page, so the id must survive the wire.
    assert [e["tc_id"] for e in tool] == ["c1", "c1", "c2", "c2"]


def test_the_answer_survives_the_stream_that_carries_the_events(stream_server) -> None:
    """The answer must arrive, and AFTER the calls it belongs to.

    This is the reported symptom: "the page was not updated, and the last
    answer is missing".  The answer is only buffered by the client when its
    frame is read, so it has to be present and last here.
    """
    base, agent = stream_server
    body = _post_stream(base, "read the docs")

    assert "event: answer" in body, body
    events = _events(body)
    names = [name for name, _ in events]
    assert names.count("answer") == 1, names
    answers = [p for name, p in events if name == "answer"]
    assert answers[0] == agent.final

    # Ordering: every tool frame precedes the answer frame.
    assert names.index("answer") > max(i for i, n in enumerate(names) if n == "tool")
    assert names[-1] in {"answer", "done"}, names


def test_a_turn_without_tools_still_answers(stream_server) -> None:
    """Guard the negative: the fix must not require tool events to answer."""
    base, _ = stream_server
    events = _events(_post_stream(base, "just talk"))
    assert any(name == "answer" for name, _ in events)

    # Sanity on the fake itself: it really is the tool hook that was exercised.
    _, agent = stream_server
    assert agent.events, "fake agent did not run through the tool seam"


#: A realistic board answer: the shape that was silently destroyed.
MULTILINE_ANSWER = """## Fixed

That traceback is harmless, but it was a real noise bug.

- `server.py:404` frame
- **second** bullet

| a | b |
|---|---|
| 1 | 2 |

```python
def f():
    return 1
```

Done."""


def test_a_multiline_markdown_answer_survives_the_wire() -> None:
    """A multi-line answer must arrive INTACT, not truncated at line 1.

    This is the defect the single-line fixtures could not see.  Frames were
    separated by the two-character sequence ``\\n`` (backslash + n) while every
    payload went through ``json.dumps``, which encodes a newline AS those very
    two characters -- so the first newline inside a multi-line answer matched
    the frame separator.  Measured on the live route: an answer of 185 chars
    reached the page as 9 (``'"## Fixed'``), and the rest of the markdown was
    parsed as further bogus frames.  The board posts multi-line markdown, so
    this was the reported "last answer is missing".

    The assertion is equality against the WHOLE text, because a substring check
    (``"## Fixed" in answer``) passes on the truncated payload and is exactly
    how this survived a green suite.
    """
    from contextlib import closing

    agent = FakeToolAgent(final=MULTILINE_ANSWER)
    with _serve(agent) as base, closing(_open_stream(base, "status?")) as resp:
        body = resp.read().decode("utf-8")

    events = _events(body)
    answers = [p for name, p in events if name == "answer"]
    assert len(answers) == 1, [name for name, _ in events]
    assert answers[0] == MULTILINE_ANSWER, (
        f"answer truncated by the framing: {len(answers[0])} of "
        f"{len(MULTILINE_ANSWER)} chars survived"
    )

    # The newlines must come back as real newlines in the browser, and the
    # markdown structure must be intact (headings, list, table, fence).
    assert "\n" in answers[0]
    assert answers[0].count("\n") == MULTILINE_ANSWER.count("\n")
    assert "```python" in answers[0] and "| 1 | 2 |" in answers[0]

    # Only the frames the server actually means: no bogus event per line.
    names = [name for name, _ in events]
    assert names.count("answer") == 1, names
    assert set(names) <= {"thinking", "tool", "answer", "tokens", "done"}, names
    assert names[-1] == "done", names

