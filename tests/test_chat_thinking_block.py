"""Regression: a turn must show its chain-of-thought ONCE, not twice.

Reported symptom: the dashboard page at /chat.html rendered the "thinking"
panel and then the SAME chain-of-thought again below it, so a long turn read as
a wall of duplicated text (the paste showed "... I copy edit You copy edit ..."
and "thinking <wall> thinking <wall>").

Root cause: the ``.thinking-block`` <details> was created at TWO independent
sites in ``send()``:

* the live stream path, on the first ``event: thinking`` frame, and
* the commit path at the end of the turn, which built a brand-new <details>
  from ``data.thinking`` without looking for the block the stream had already
  inserted.

A turn whose thinking arrives in pieces therefore inserted the block during
streaming AND a second full copy when it committed. Both sites now go through
``thinkingPre(turn)``, which is the single creation point and reuses an
existing block.

These tests run the page's REAL ``thinkingPre()`` under node against a small
DOM, and additionally pin that the page has exactly one creation site.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

_PAGE = Path(__file__).resolve().parents[1] / "static" / "chat.html"


def _page() -> str:
    return _PAGE.read_text(encoding="utf-8")


#: Driver: the exact sequence a streamed turn produces - a live "thinking"
#: event, a second one (thinking arrives per round), then the commit that
#: re-sends the whole chain in ``data.thinking``.
_DRIVER = r"""
const out = {};
const turn = makeTurn();

// 1) live "thinking" events: the stream path calls thinkingPre() each time.
let pre = thinkingPre(turn);
pre.textContent = "round one";
pre = thinkingPre(turn);
pre.textContent = "round one\nround two";
out.afterStream = blocks(turn);

// 2) the commit path re-sends the whole chain (data.thinking).
const commitPre = thinkingPre(turn);
commitPre.textContent = "round one\nround two\nfinal";
out.afterCommit = blocks(turn);

// The visible chain is the committed one, in ONE block.
out.text = commitPre.textContent;
out.summary = turn.wrap.children[0].children[0].textContent;

function blocks(t) {
  return t.wrap.children.filter(
    (c) => String(c.className || "").split(/\s+/).indexOf("thinking-block") >= 0
  ).length;
}
process.stdout.write(JSON.stringify(out));
"""


def _run(tmp_path) -> dict:
    from test_chat_markdown import _extract_functions
    from test_chat_tool_events import TestPageCallRowsAreRobust

    script = (
        TestPageCallRowsAreRobust._DOM
        + "\n"
        + _extract_functions(("thinkingPre",))
        + "\n"
        + _DRIVER
    )
    path = tmp_path / "thinking_block.js"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(NODE), str(path)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@requires_node
def test_stream_and_commit_share_one_thinking_block(tmp_path) -> None:
    """The block created while streaming is REUSED by the commit."""
    out = _run(tmp_path)

    # The bug: this was 2 after the commit (stream block + a fresh copy).
    assert out["afterStream"] == 1, out
    assert out["afterCommit"] == 1, out
    # And the single block carries the full, committed chain.
    assert out["text"] == "round one\nround two\nfinal", out
    assert out["summary"] == "thinking", out


def test_the_page_creates_the_thinking_block_in_exactly_one_place() -> None:
    """One creation site: a second one is how the duplicate came back."""
    code = "\n".join(
        line for line in _page().splitlines() if not line.strip().startswith("//")
    )

    assert code.count('className = "thinking-block"') == 1, (
        "chat.html builds .thinking-block in more than one place - route it "
        "through thinkingPre() so a streamed turn cannot show it twice"
    )
    # Both the live stream and the commit must go through the helper. Count
    # CALLS only: the definition line itself contains "thinkingPre(turn)".
    calls = [
        line
        for line in code.splitlines()
        if "thinkingPre(turn)" in line
        and not line.strip().startswith("function thinkingPre(")
    ]
    assert len(calls) == 2, calls
