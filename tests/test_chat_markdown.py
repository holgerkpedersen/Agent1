"""Regression tests for Markdown rendering in the /chat page.

The agent answers in Markdown, and the page used to show the SOURCE: ``**bold**``
arrived as literal asterisks, ``## Heading`` as a line starting with hashes, and
a table as a wall of pipes.  The question behind this file is the one the user
asked - "can we see the MD content as HTML in this page now?" - and the answer
it locks in is "yes, but ONLY for actual markdown".

That qualifier is the whole point, because the same bubble also shows file
listings and plain prose answers.  So these tests guard both directions:

* markdown becomes structure (heading, list, table, bold, inline code, link);
* everything else renders exactly as before - a listing that starts with
  ``* file.txt`` must not turn into a bullet list, ``snake_case`` must keep its
  underscores, and an ordinary multi-line answer must keep its line breaks
  without gaining block margins.

The functions are extracted from the page and executed under node (the same
technique as ``test_chat_code_blocks``), so the tests cannot drift from what the
browser actually runs.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "chat.html"

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

#: Every module-level pattern the renderer reads, in declaration order.
_CONSTS = (
    "URL_RE",
    "ATX_RE",
    "HR_RE",
    "BULLET_RE",
    "NUMBERED_RE",
    "QUOTE_RE",
    "TABLE_SEP_RE",
    "PATHISH_RE",
    "MD_LINK_RE",
    "FENCE_RE",
)

#: Everything the renderer needs, in dependency order.
_FUNCTIONS = (
    "linkify",
    "hasInlineMarkdown",
    "inlineMode",
    "inlineRest",
    "appendMdLink",
    "inlineMd",
    "tableCells",
    "cellAlign",
    "looksLikeTable",
    "inlineBlock",
    "appendList",
    "renderMarkdown",
    "splitFences",
    "actionButton",
    "codeBlock",
    "renderRich",
)


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def _extract_functions(names: tuple[str, ...]) -> str:
    """Pull the named function bodies out of the page, in the given order."""
    html = _page()
    chunks = []
    for name in names:
        start = html.index("function " + name + "(")
        brace = html.index("{", start)
        depth = 0
        for index in range(brace, len(html)):
            char = html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    chunks.append(html[start : index + 1])
                    break
        else:  # pragma: no cover - guards the extraction contract
            raise AssertionError(f"unbalanced braces in {name}()")
    return "\n".join(chunks)


def _extract_const(name: str) -> str:
    """Pull one ``const NAME = <expr>;`` declaration out of the page."""
    html = _page()
    match = re.search(r"^const " + re.escape(name) + r" = .*?;$", html, re.S | re.M)
    assert match is not None, f"const {name} not found in chat.html"
    return match.group(0)


#: A small DOM: enough of createElement/appendChild/dataset/style/firstChild for
#: the renderer, recording a real tree so assertions can read structure instead
#: of string-matching HTML.
_DOM = r"""
class Node_ {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.attrs = {};
    this.style = {};
    this._text = null;
    this.className = "";
    this.title = "";
    this.type = "";
    this.hidden = false;
    this.rawText = "";
  }
  get firstChild() { return this.children.length ? this.children[0] : null; }
  removeChild(child) {
    const at = this.children.indexOf(child);
    if (at >= 0) this.children.splice(at, 1);
    return child;
  }
  // The real DOM property REPLACES the children with one text node; reading it
  // walks the tree. A text node keeps its own text and has no children.
  set textContent(value) {
    this._text = null;
    this.children = [];
    if (value !== "" && value !== null && value !== undefined) {
      this.appendChild(document.createTextNode(String(value)));
    }
  }
  get textContent() {
    if (this.tag === "#text") return this._text;
    return this.children.map((child) => child.textContent).join("");
  }
  appendChild(child) { this.children.push(child); return child; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
  querySelector() { return null; }
}
const document = {
  createElement: (tag) => new Node_(tag),
  createTextNode: (t) => {
    const n = new Node_("#text");
    n._text = String(t);
    return n;
  },
};
const copyCalls = [];
function copyText(text, btn) { copyCalls.push({text: text}); }
"""

_DRIVER = r"""
function dump(node) {
  return {
    tag: node.tag,
    cls: node.className || "",
    text: node.textContent,
    raw: node._text,
    ds: node.dataset || {},
    align: node.style ? (node.style.textAlign || "") : "",
    nodes: (node.children || []).map(dump),
  };
}
const out = {};
const cases = JSON.parse(process.argv[2]);
for (const [name, text] of Object.entries(cases)) {
  const box = document.createElement("div");
  renderRich(box, text);
  out[name] = {md: box.dataset.md || "", html: dump(box)};
}
process.stdout.write(JSON.stringify(out));
"""


def _run_cases(cases: dict[str, str], tmp_path: Path) -> dict:
    """Render every (name, text) pair through the page's real renderer."""
    driver = (
        _DOM
        + "\n"
        + "\n".join(_extract_const(name) for name in _CONSTS)
        + "\n"
        + _extract_functions(_FUNCTIONS)
        + "\n"
        + _DRIVER
    )
    script = tmp_path / "md_driver.js"
    script.write_text(driver, encoding="utf-8")
    result = subprocess.run(
        [str(NODE), str(script), json.dumps(cases)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _tags(node: dict) -> list[str]:
    return [child["tag"] for child in node["nodes"]]


def _all_tags(node: dict) -> list[str]:
    """Every tag in the rendered tree, depth first."""
    tags = []
    for child in node["nodes"]:
        tags.append(child["tag"])
        tags.extend(_all_tags(child))
    return tags


def _prose(out: dict, name: str) -> dict:
    """The prose node holding a reply's markdown (the first one rendered)."""
    prose = [
        node
        for node in out[name]["html"]["nodes"]
        if node["tag"] == "div" and "prose" in node["cls"]
    ]
    assert prose, f"no prose node in {_tags(out[name]['html'])}"
    return prose[0]


def _md_mode(out: dict, name: str) -> str:
    """The layout mode the renderer chose for the reply's prose."""
    return _prose(out, name)["ds"].get("md", "")


def _find(node: dict, tag: str) -> list[dict]:
    """Every node with *tag* in the rendered tree."""
    hits = []
    for child in node["nodes"]:
        if child["tag"] == tag:
            hits.append(child)
        hits.extend(_find(child, tag))
    return hits


@requires_node
def test_heading_becomes_an_header_tag(tmp_path: Path) -> None:
    out = _run_cases({"doc": "## Results\n\nAll good."}, tmp_path)
    doc = out["doc"]["html"]
    assert _md_mode(out, "doc") == "rich"
    assert "h2" in _all_tags(doc), _all_tags(doc)
    assert "Results" in doc["text"]
    assert "## " not in doc["text"], "the hash marker leaked into the text"


@requires_node
def test_bold_bullets_and_a_table_become_real_structure(tmp_path: Path) -> None:
    text = (
        "**Verdict**: neutral\n"
        "\n"
        "- trend is flat\n"
        "- volume is low\n"
        "\n"
        "| metric | value |\n"
        "| --- | ---: |\n"
        "| rows | 108 |\n"
    )
    out = _run_cases({"report": text}, tmp_path)
    doc = out["report"]["html"]
    assert _md_mode(out, "report") == "rich"

    strong = _find(doc, "strong")
    assert strong and "Verdict" in strong[0]["text"], "**bold** must become <strong>"

    lists = _find(doc, "ul")
    assert lists, "dash bullets must become a <ul>"
    items = _find(lists[0], "li")
    assert [item["text"] for item in items] == ["trend is flat", "volume is low"]

    tables = _find(doc, "table")
    assert tables, "a header + separator row must become a <table>"
    heads = [cell["text"] for cell in _find(tables[0], "th")]
    assert heads == ["metric", "value"]
    cells = _find(tables[0], "td")
    assert [cell["text"] for cell in cells] == ["rows", "108"]
    assert cells[1]["align"] == "right", "the :---: separator sets alignment"
    assert "|" not in doc["text"], "the pipe markers leaked into the text"


@requires_node
def test_plain_answer_keeps_its_line_breaks_and_stays_tight(tmp_path: Path) -> None:
    text = "First line of the answer\nSecond line of the answer"
    out = _run_cases({"plain": text}, tmp_path)
    assert _md_mode(out, "plain") == "tight", "prose must not switch to block layout"
    inner = _prose(out, "plain")["nodes"]
    assert len(inner) == 1, _tags(_prose(out, "plain"))
    block = inner[0]
    assert block["cls"] == "md-p md-plain"
    # Text, a break, text: the shape .prose (pre-wrap) used to give.
    assert _tags(block) == ["#text", "br", "#text"], _tags(block)
    # A <br> carries the break, so textContent has no newline in it; the shape
    # above is what proves the line break survived.
    assert block["text"] == text.replace("\n", "")


@requires_node
def test_a_star_listing_keeps_its_filenames_literal(tmp_path: Path) -> None:
    """``* file.txt`` is a list item in real markdown, but never emphasis.

    The renderer may turn the three lines into a <ul> (that is what markdown
    does with a marker followed by a space). What it must NOT do is eat the
    asterisks as emphasis or mangle the filenames.
    """
    text = "* file.txt\n* other.txt\n* third.txt"
    out = _run_cases({"listing": text}, tmp_path)
    doc = out["listing"]["html"]
    assert not _find(doc, "em"), "the marker must not become emphasis"
    assert not _find(doc, "strong"), "the marker must not become bold"
    for name in ("file.txt", "other.txt", "third.txt"):
        assert name in doc["text"], f"{name} was mangled into {doc['text']!r}"
    assert "*" not in doc["text"], "the markers were left in the rendered text"


@requires_node
def test_snake_case_is_not_emphasis(tmp_path: Path) -> None:
    out = _run_cases({"code": "call open_market_data_path and retry"}, tmp_path)
    doc = out["code"]["html"]
    assert not _find(doc, "em"), "intra-word underscores are not markdown"
    assert doc["text"] == "call open_market_data_path and retry"


@requires_node
def test_a_pipe_block_without_a_separator_stays_text(tmp_path: Path) -> None:
    """A drawing of pipes is output, not a table: no separator row, no table."""
    text = "| a | b |\nno separator here"
    out = _run_cases({"pipes": text}, tmp_path)
    assert not _find(out["pipes"]["html"], "table")
    assert "| a | b |" in out["pipes"]["html"]["text"]


@requires_node
def test_inline_code_and_links_are_built_as_nodes(tmp_path: Path) -> None:
    text = "Run `pytest -q` then see [the docs](https://example.com/doc)."
    out = _run_cases({"inline": text}, tmp_path)
    doc = out["inline"]["html"]
    codes = _find(doc, "code")
    assert codes and codes[0]["text"] == "pytest -q"
    links = _find(doc, "a")
    assert links, "a markdown link must become an anchor"
    assert links[0]["text"] == "the docs"
    # No markup reaches the document as text: the page has no innerHTML sink.
    assert "<code>" not in doc["text"] and "**" not in doc["text"]


@requires_node
def test_markdown_inside_a_code_fence_stays_literal(tmp_path: Path) -> None:
    text = "```python\n# not a heading\ntotal = 1 | 2\n```"
    out = _run_cases({"fenced": text}, tmp_path)
    doc = out["fenced"]["html"]
    assert _tags(doc) == ["figure"], _tags(doc)
    figures = _find(doc, "figure")
    assert _find(figures[0], "h1") == [], "a # line inside code is a comment"
    assert figures[0]["text"].count("# not a heading") == 1


@requires_node
def test_a_link_to_a_non_http_target_is_not_made_clickable(tmp_path: Path) -> None:
    """Hrefs stay http(s): the renderer must not build a javascript: anchor."""
    out = _run_cases({"bad": "[click](javascript:alert(1))"}, tmp_path)
    links = _find(out["bad"]["html"], "a")
    for link in links:
        assert not str(link.get("text", "")).startswith("javascript:")
    html = _page()
    assert "javascript:" not in html.split("function appendMdLink(")[1].split("\n}")[0]


def test_render_rich_sends_prose_through_the_markdown_renderer() -> None:
    """The renderer, not linkify(), must own prose segments of a reply."""
    html = _page()
    assert "function renderMarkdown(" in html
    assert re.search(r"renderMarkdown\(prose, segment\.content\)", html), (
        "prose segments must be rendered as markdown"
    )
    assert "linkify(prose, segment.content)" not in html


def test_the_page_has_no_innerhtml_sink_for_replies() -> None:
    """Markdown must not be the feature that introduces an XSS hole."""
    html = _page()
    uses = [
        line
        for line in html.splitlines()
        if "innerHTML" in line and not line.strip().startswith("//")
    ]
    assert uses == [], uses
