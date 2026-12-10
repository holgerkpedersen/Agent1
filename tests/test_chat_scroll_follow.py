"""Regression: the transcript must follow a turn that GROWS IN PLACE.

Reported: "The scrollbar is not focusing on the Conversation at the bottom, so
the user has to scroll down manually during the execution of a prompt."

A live turn does not append messages, it grows them: the chain-of-thought
``<pre>`` is rewritten on every "thinking" event and the tool-call list gains a
row per call.  Both are inserted ABOVE the pending bubble, so ``scrollHeight``
climbs while ``scrollTop`` stays put and the newest line slides out of view.
``scrollToLatest()`` was only called from ``appendMessage()`` and at the END of
``send()``, which is why the page sat still for the whole run.

There was a second, subtler half: ``scrollToLatest()`` sets ``scrollTop``, the
browser echoes that back as a "scroll" event, and ``onTranscriptScroll`` read
its own echo as the reader scrolling away - so following switched itself OFF on
the very first append.  This test models that echo explicitly (see
``flushEchoes``), because a test that only grew the box and then called
``followTail()`` would pass even with the bug present.

The helpers below are the page's REAL functions, extracted from ``chat.html``
(``isNearBottom`` / ``scrollToLatest`` / ``followTail`` / ``showJumpButton`` /
``onTranscriptScroll`` plus ``STICK_STATE``).  The scroll box is a fake that
behaves like the browser in the two ways that matter: ``scrollTop`` clamps to
the content height, and a change to it queues ONE coalesced "scroll" event that
the test delivers at a chosen moment.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

#: Enough of a DOM for the scroll helpers: ``$`` returns the two elements they
#: touch, and the transcript is a box with a clamped ``scrollTop``.
_HARNESS = r"""
const events = [];
const elements = {jumpLatest: {hidden: true}};

const box = {
  scrollHeight: 600,
  clientHeight: 400,
  _top: 200,
  get scrollTop() { return this._top; },
  set scrollTop(value) {
    const max = Math.max(0, this.scrollHeight - this.clientHeight);
    const next = Math.max(0, Math.min(value, max));
    if (next !== this._top) {
      this._top = next;
      events.push(1);          // the browser echoes this as a "scroll" event
    }
  },
};
elements.messages = box;

function $(id) { return elements[id] || null; }

//: Deliver the pending scroll event. Real browsers COALESCE scroll events, so
//: however many times we set scrollTop, the page sees one "scroll" - and it
//: arrives AFTER the next growth, which is exactly what killed following.
function flushEchoes() {
  if (!events.length) return;
  events.length = 0;
  onTranscriptScroll();
}

//: The browser's notion of "is the newest line visible".
function atBottom() {
  return box.scrollHeight - box.scrollTop - box.clientHeight === 0;
}

const out = {distances: [], tops: []};
"""

_DRIVER = r"""
// ---- 1. follow a turn that grows in place, with the echo landing late -----
for (let i = 0; i < 12; i += 1) {
  // Every third step is a big thinking chunk; the others are single tool rows.
  box.scrollHeight += (i % 3 === 0) ? 900 : 60;
  // The echo of the PREVIOUS scroll arrives now, when the box is ALREADY
  // taller - the page must not mistake it for the reader scrolling away.
  flushEchoes();
  followTail();
  out.distances.push(box.scrollHeight - box.scrollTop - box.clientHeight);
  out.tops.push(box.scrollTop);
}
out.followedAtBottom = atBottom();
out.jumpHiddenWhileFollowing = elements.jumpLatest.hidden;

// ---- 2. a reader who scrolled up keeps their place ------------------------
box.scrollTop = 0;          // a real user scroll: no programmatic marking
flushEchoes();
out.stuckAfterUserScroll = STICK_STATE.stuck;
const topBeforeGrowth = box.scrollTop;
box.scrollHeight += 1200;
flushEchoes();
followTail();
out.movedWhileReading = box.scrollTop !== topBeforeGrowth;
out.jumpHiddenWhileReading = elements.jumpLatest.hidden;

// ---- 3. the button re-arms following -------------------------------------
scrollToLatest(true);
out.recoveredAtBottom = atBottom();
box.scrollHeight += 700;
flushEchoes();
followTail();
out.followsAgainAtBottom = atBottom();
out.jumpHiddenAfterRecovery = elements.jumpLatest.hidden;

process.stdout.write(JSON.stringify(out));
"""


def _build_script(driver: str | None = None) -> str:
    """Harness + the page's real scroll helpers, in dependency order."""
    from test_chat_markdown import _extract_const, _extract_functions

    helpers = _extract_functions(
        (
            "isNearBottom",
            "scrollToLatest",
            "followTail",
            "showJumpButton",
            "onTranscriptScroll",
        )
    )
    return "\n".join(
        (
            _HARNESS,
            _extract_const("STICK_STATE"),
            helpers,
            driver if driver is not None else _DRIVER,
        )
    )


def _run(script: str, tmp_path, name: str) -> dict:
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(NODE), str(path)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _page() -> str:
    from test_chat_markdown import _page as page_text

    return page_text()


@requires_node
def test_a_growing_turn_keeps_the_newest_line_in_view(tmp_path) -> None:
    """The bug: the transcript froze while thinking and tool rows arrived."""
    out = _run(_build_script(), tmp_path, "scroll_follow.js")

    # After EVERY growth the newest line is on screen, not just at the end.
    assert out["distances"] == [0] * 12, out["distances"]
    assert out["followedAtBottom"] is True, out
    # Following means no "new messages below" nag.
    assert out["jumpHiddenWhileFollowing"] is True, out


@requires_node
def test_a_reader_who_scrolled_up_is_not_yanked_back(tmp_path) -> None:
    """Following must never fight the reader: that is the older scroll rule."""
    out = _run(_build_script(), tmp_path, "scroll_reader.js")

    assert out["stuckAfterUserScroll"] is False, out
    # Growth while reading back does not move the transcript...
    assert out["movedWhileReading"] is False, out
    # ...but the page does say that more arrived below.
    assert out["jumpHiddenWhileReading"] is False, out


@requires_node
def test_the_jump_button_re_arms_following(tmp_path) -> None:
    """After a jump the transcript follows again - the reader opted back in."""
    out = _run(_build_script(), tmp_path, "scroll_recover.js")

    assert out["recoveredAtBottom"] is True, out
    assert out["followsAgainAtBottom"] is True, out
    assert out["jumpHiddenAfterRecovery"] is True, out


@requires_node
def test_a_missing_transcript_never_throws(tmp_path) -> None:
    """The helpers run on every stream frame: a missing box must be a no-op."""
    driver = r"""
const noBox = {};
// Every helper the stream loop calls, against a page with no transcript.
try {
  isNearBottom();
  scrollToLatest(false);
  scrollToLatest(true);
  followTail();
  onTranscriptScroll();
  noBox.threw = null;
} catch (e) {
  noBox.threw = String(e && e.message);
}
process.stdout.write(JSON.stringify(noBox));
"""
    script = _build_script(driver).replace(
        "elements.messages = box;",
        "elements.messages = undefined;  // a page with no transcript card",
    )
    out = _run(script, tmp_path, "scroll_nobox.js")
    assert out["threw"] is None, out


def test_the_live_turn_follows_on_thinking_and_on_tool_events() -> None:
    """Both growth points call followTail(); one without the other is a freeze.

    The scroll helpers are only useful if the stream loop asks them to run.
    Thinking events rewrite the ``<pre>`` and tool events add a row - if either
    branch stops following, the page goes still for that whole stretch of the
    turn, which is what the user reported.
    """
    from test_chat_markdown import _extract_functions

    body = _extract_functions(("send",))
    assert body.count("followTail()") == 2, (
        "send() must follow the tail on both growth points "
        "(thinking events AND tool events)"
    )
    # And it must be the follow call, not a bare jump that ignores the reader.
    assert "scrollToLatest()" not in body, body
