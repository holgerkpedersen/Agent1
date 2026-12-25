"""Tests for the read-only arXiv NLP tool (parsing, paging, handler, schema).

Everything here runs offline: the network is patched at
``agent_core.tools.arxiv._http_get`` so no test ever reaches arxiv.org.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest

from agent_core.tool_schemas import NLP_TOOL_NAMES, NLP_TOOL_SCHEMAS
from agent_core.tools import arxiv as ax
from agent_core.tools.arxiv import (
    UNTRUSTED_MARKER,
    ArxivError,
    format_page,
    format_results,
    html_to_text,
    load_paper_text,
    normalize_id,
    parse_feed,
    read_paper,
    reset_throttle,
)

_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2402.08954v2</id>
    <title>Attention Is All You Need   Again</title>
    <summary>A study of   attention.</summary>
    <published>2024-02-14T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
  </entry>
</feed>
"""

_HTML = """<html><body><article>
<h1>Title</h1>
<script>var evil = 1;</script>
<p>First paragraph.</p>
<p>Second paragraph.</p>
</article></body></html>"""


@pytest.fixture(autouse=True)
def _no_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Throttle waits are real sleeps; make them free for the tests."""
    reset_throttle()
    monkeypatch.setattr(ax, "_sleep", lambda _s: None)
    monkeypatch.setattr(ax, "_monotonic", lambda: 1000.0)


class TestNormalizeId:
    @pytest.mark.parametrize(
        "raw",
        [
            "2402.08954",
            "2402.08954v2",
            "math.GT/0309136",
            "arXiv:2402.08954",
            "https://arxiv.org/abs/2402.08954",
            "https://arxiv.org/pdf/2402.08954v1.pdf",
            "  2402.08954  ",
        ],
    )
    def test_accepts_known_shapes(self, raw: str) -> None:
        assert normalize_id(raw)

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "https://evil.example/abs/2402.08954",
            "https://arxiv.org/abs/../../etc/passwd",
            "../secret",
            "not-an-id",
        ],
    )
    def test_rejects_everything_else(self, raw: str) -> None:
        with pytest.raises(ArxivError):
            normalize_id(raw)

    def test_strips_url_prefix_and_version_kept(self) -> None:
        assert normalize_id("https://arxiv.org/abs/2402.08954v2") == "2402.08954v2"


class TestParseFeed:
    def test_parses_metadata(self) -> None:
        results = parse_feed(_FEED)
        assert len(results) == 1
        r = results[0]
        assert r["id"] == "2402.08954v2"
        assert r["title"] == "Attention Is All You Need Again"
        assert r["authors"] == ["Ada Lovelace", "Alan Turing"]
        assert r["published"] == "2024-02-14"
        assert r["primary_category"] == "cs.CL"
        assert r["categories"] == ["cs.CL", "cs.LG"]

    def test_broken_xml_is_an_arxiv_error(self) -> None:
        with pytest.raises(ArxivError):
            parse_feed(b"<feed><entry>")


class TestFormatResults:
    def test_marks_results_untrusted_and_numbered(self) -> None:
        out = format_results("attention", parse_feed(_FEED))
        assert UNTRUSTED_MARKER in out
        assert "1. Attention Is All You Need Again" in out
        assert "id: 2402.08954v2" in out

    def test_empty_results_message(self) -> None:
        assert "No arXiv papers found" in format_results("nothing", [])


class TestHtmlToText:
    def test_drops_scripts_and_keeps_paragraphs(self) -> None:
        text = html_to_text(_HTML)
        assert "evil" not in text
        assert "First paragraph." in text
        assert "Second paragraph." in text


class TestReadPaper:
    def test_pages_with_offset_and_limit(self) -> None:
        text = "\n".join(f"line {i}" for i in range(1, 21))
        page = format_page("2402.08954", text, "html", offset=5, limit=3)
        assert "showing 5-7" in page
        assert "line 5" in page and "line 7" in page
        assert "line 8" not in page
        assert UNTRUSTED_MARKER in page
        assert 'offset=8' in page  # continue hint

    def test_offset_past_end_is_reported(self) -> None:
        page = format_page("2402.08954", "one\ntwo", "html", offset=99)
        assert "beyond the end" in page

    def test_cache_is_reused_without_a_request(self, tmp_path: Any) -> None:
        cache = ax._cache_path(tmp_path, "2402.08954")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("cached paper text", encoding="utf-8")
        with patch.object(ax, "_http_get") as mock_get:
            text, source = load_paper_text("2402.08954", workspace=tmp_path)
        assert (text, source) == ("cached paper text", "cache")
        mock_get.assert_not_called()

    def test_html_route_writes_the_cache(self, tmp_path: Any) -> None:
        with patch.object(ax, "_http_get", return_value=_HTML.encode()):
            text, source = load_paper_text("2402.08954", workspace=tmp_path)
        assert source == "html"
        assert "First paragraph." in text
        assert ax._cache_path(tmp_path, "2402.08954").is_file()

    def test_no_extractable_text_is_an_error(self, tmp_path: Any) -> None:
        with patch.object(ax, "_http_get", return_value=b"<html></html>"):
            with patch.object(ax, "pdf_to_text", return_value="   "):
                with pytest.raises(ArxivError):
                    load_paper_text("2402.08954", workspace=tmp_path)

    def test_read_paper_uses_the_cache(self, tmp_path: Any) -> None:
        cache = ax._cache_path(tmp_path, "2402.08954")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("alpha\nbeta\ngamma", encoding="utf-8")
        out = read_paper("2402.08954", offset=2, limit=1, workspace=tmp_path)
        assert "beta" in out
        assert "alpha" not in out


class TestHandler:
    def _run(self, args: dict[str, Any], tmp_path: Any) -> str:
        from agent_core.handlers.nlp_tools import _nlp_arxiv

        class FakeAgent:
            workspace = str(tmp_path)
            _nlp_workspace = None

        return asyncio.run(_nlp_arxiv(FakeAgent(), args))

    def test_bad_mode_is_a_clean_error(self, tmp_path: Any) -> None:
        out = self._run({"mode": "crawl"}, tmp_path)
        assert out.startswith("Error:")

    def test_missing_query_is_a_clean_error(self, tmp_path: Any) -> None:
        assert self._run({"mode": "search"}, tmp_path).startswith("Error:")

    def test_missing_id_is_a_clean_error(self, tmp_path: Any) -> None:
        assert self._run({"mode": "read"}, tmp_path).startswith("Error:")

    def test_invalid_id_never_raises(self, tmp_path: Any) -> None:
        out = self._run({"mode": "read", "id": "https://evil.example/x"}, tmp_path)
        assert out.startswith("arXiv error:")

    def test_search_returns_formatted_results(self, tmp_path: Any) -> None:
        with patch.object(ax, "_http_get", return_value=_FEED):
            out = self._run({"mode": "search", "query": "attention"}, tmp_path)
        assert "arXiv results for: attention" in out
        assert UNTRUSTED_MARKER in out

    def test_read_returns_paged_text(self, tmp_path: Any) -> None:
        with patch.object(ax, "_http_get", return_value=_HTML.encode()):
            out = self._run(
                {"mode": "read", "id": "2402.08954", "limit": 5}, tmp_path
            )
        assert "arXiv:2402.08954" in out
        assert "First paragraph." in out


class TestSchema:
    def test_arxiv_is_advertised(self) -> None:
        assert "arxiv" in NLP_TOOL_NAMES
        names = [s["function"]["name"] for s in NLP_TOOL_SCHEMAS]
        assert names.count("arxiv") == 1

    def test_required_mode_is_declared_with_enum(self) -> None:
        schema = next(
            s for s in NLP_TOOL_SCHEMAS if s["function"]["name"] == "arxiv"
        )
        params = schema["function"]["parameters"]
        assert params["required"] == ["mode"]
        assert params["properties"]["mode"]["enum"] == ["search", "read"]

    def test_arxiv_is_read_only_in_plan_mode(self) -> None:
        from agent_core.modes import PLAN_MODE_TOOLS

        assert "arxiv" in PLAN_MODE_TOOLS
