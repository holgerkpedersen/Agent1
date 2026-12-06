"""Browser regression: a markdown reply must PAINT as HTML, not as source.

This closes the last gap in the /chat rendering story.  Two defects were fixed
at the transport seam and the parser seam separately:

* ``_sse_frame`` framed events with the literal two characters ``\\`` + ``n``
  while ``json.dumps`` encodes an in-string newline as those SAME two
  characters, so a multi-line answer was cut at its first newline (the page
  showed ``"## Fixed`` and no answer);
* the "thinking" block was created by BOTH the live stream handler and the
  end-of-turn commit, so a streamed turn rendered the chain twice.

Both were proven at their own seam (``test_chat_stream_http.py``,
``test_chat_markdown.py``, ``test_chat_thinking_block.py``).  Neither proves
that the bytes leaving the server are the bytes the real page parses, and that
the real ``renderMarkdown`` then paints them as DOM.  This module does: it
serves the REAL ``static/chat.html``, feeds it a REAL multi-line SSE body (with
the frame separator built exactly as ``_sse_frame`` builds it, so the test
cannot drift back to the literal-``\\n`` bug), and asserts on the LIVE DOM.

Playwright is a local dev extra, so the module skips cleanly when it or its
browser is missing.
"""

from __future__ import annotations

import json

import pytest

from tests.test_chat_page_browser import chat_url  # noqa: F401  (pytest fixture)
from tests.test_chat_page_browser import requires_browser

pytestmark = pytest.mark.browser

#: A reply that exercises every construct the page claims to render: an ATX
#: heading, bold, a bullet list, an inline link, a table with a separator row
#: and a fenced code block whose content must stay literal.
MARKDOWN_REPLY = "\n".join(
    [
        "## Fixed",
        "",
        "That traceback was **harmless**.",
        "",
        "- `server.py:404`",
        '- see [the docs](https://example.com/docs)',
        "",
        "| name | qty |",
        "| --- | --- |",
        "| alpha | 1 |",
        "",
        "```python",
        "def f():",
        "    return 1",
        "```",
    ]
)

#: The chain-of-thought arrives in PIECES: the bug showed the whole chain twice
#: whenever it was streamed (live handler + commit), so a single-piece payload
#: would not have caught it.
THINKING_PIECES = ["step one: read the traceback.", "step two: fix the frame."]


def _sse(name: str, payload) -> str:
    """One SSE frame with a REAL newline separator, exactly like ``_sse_frame``."""
    return "event: " + name + "\ndata: " + json.dumps(payload) + "\n\n"


def _stream_body() -> str:
    body = ""
    for piece in THINKING_PIECES:
        body += _sse("thinking", piece)
    body += _sse("tool", {"phase": "start", "tc_id": "c1", "action": "reading a.py"})
    body += _sse(
        "tool",
        {"phase": "end", "tc_id": "c1", "ok": True, "summary": "a.py (12 lines)"},
    )
    body += _sse("answer", MARKDOWN_REPLY)
    body += _sse("done", "stub/model")
    return body


@pytest.fixture()
def markdown_page(request):
    """A real page whose /api/chat/stream returns our markdown + thinking body.

    The URL comes from ``test_chat_page_browser.chat_url`` via
    ``request.getfixturevalue``: that fixture is imported at module level only
    so pytest can register it, and naming it as an argument here would make the
    import a redefinition (F811).
    """
    chat_page_url = request.getfixturevalue("chat_url")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "console",
            lambda m: errors.append(m.text) if m.type == "error" else None,
        )
        page.route(
            "**/api/chat/history",
            lambda r: r.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"messages": [], "model": "stub/model"}),
            ),
        )
        page.route(
            "**/api/chat/commands",
            lambda r: r.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"commands": []}),
            ),
        )
        body = _stream_body()
        page.route(
            "**/api/chat/stream",
            lambda r: r.fulfill(
                status=200, content_type="text/event-stream", body=body
            ),
        )
        page.goto(chat_page_url, wait_until="domcontentloaded")
        page.wait_for_selector("#chatInput")
        page._js_errors = errors  # type: ignore[attr-defined]
        yield page
        browser.close()


def _drive_one_turn(page) -> None:
    """Send one message and wait for the reply heading to be painted."""
    page.fill("#chatInput", "what changed?")
    page.click("#sendBtn")
    page.wait_for_selector(".msg.assistant .bubble h2")


@requires_browser
def test_a_multiline_markdown_reply_is_painted_as_html(markdown_page) -> None:
    """The whole answer survives the wire and becomes real structure in the DOM.

    This is the end-to-end assertion the two seam-level tests could not make:
    it fails if the frame separator regresses (the answer would arrive as
    ``"## Fixed`` and no ``<h2>`` would appear at all), and it fails if the
    renderer stops building nodes.
    """
    page = markdown_page
    _drive_one_turn(page)

    bubble = page.locator(".msg.assistant .bubble").first
    # 1. Real structure, not escaped source.
    assert bubble.locator("h2").count() == 1, "heading was not rendered as <h2>"
    assert bubble.locator("h2").first.inner_text().strip() == "Fixed"
    assert bubble.locator("strong").count() >= 1, "bold was not rendered"
    assert bubble.locator("li").count() >= 2, "bullet list was not rendered"
    assert bubble.locator("a[href='https://example.com/docs']").count() == 1, (
        "inline link was not built as an anchor"
    )

    # 2. The table is a real <table> with a header row and one body row.
    table = bubble.locator("table.md-table")
    assert table.count() == 1, "markdown table was not rendered as <table>"
    assert table.locator("thead th").count() == 2, "header cells missing"
    assert table.locator("tbody tr").count() == 1, "body row missing"

    # 3. The fence stayed literal: a <figure>, and NO markdown inside it.
    figure = bubble.locator("figure.code-block")
    assert figure.count() == 1, "fenced code was not rendered as a code block"
    code_text = figure.locator("code").inner_text()
    assert "    return 1" in code_text, "code indentation was lost"
    assert figure.locator("strong, a, table").count() == 0, (
        "markdown was applied INSIDE a code fence"
    )

    # 4. No raw markdown syntax leaked into the painted prose.
    painted = bubble.inner_text()
    for leaked in ("## Fixed", "| --- |", "**harmless**"):
        assert leaked not in painted, (
            f"markdown source leaked into the page: {leaked!r}"
        )

    # 5. Nothing threw while parsing the stream.
    assert page._js_errors == [], f"console/page errors: {page._js_errors}"


@requires_browser
def test_streamed_thinking_is_painted_exactly_once(markdown_page) -> None:
    """The chain-of-thought appears ONCE, in one block, in arrival order.

    Regression: the live ``thinking`` handler and the end-of-turn commit each
    created a ``.thinking-block``, so a streamed turn showed the entire chain
    twice - the page literally read "thinking <wall>" twice. Two streamed
    pieces make the duplicate unmistakable.
    """
    page = markdown_page
    _drive_one_turn(page)

    blocks = page.locator(".msg.assistant .thinking-block")
    assert blocks.count() == 1, (
        f"expected exactly one thinking block, got {blocks.count()}"
    )

    text = blocks.first.locator(".thinking-text").inner_text()
    # Both pieces are present, in the order they arrived...
    first = text.index(THINKING_PIECES[0])
    second = text.index(THINKING_PIECES[1])
    assert first < second, "thinking pieces are out of order"
    # ...and neither is repeated (a duplicated block doubled the whole chain).
    assert text.count(THINKING_PIECES[0]) == 1, "the chain was rendered twice"
    assert text.count(THINKING_PIECES[1]) == 1, "the chain was rendered twice"

    # The commit's own copy reuses the live block instead of adding a second.
    assert page.locator(".msg.assistant details.thinking-block").count() == 1
