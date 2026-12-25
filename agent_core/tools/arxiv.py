"""Read-only arXiv access for the NLP tool loop.

One tool, two modes, one host — no arbitrary URL fetching (decision #006):

* ``mode="search"`` queries the arXiv Atom API (``export.arxiv.org``) for
  metadata: title, id, authors, date, categories, abstract.
* ``mode="read"`` returns a PAGED plain-text rendering of one paper, HTML
  first (``arxiv.org/html/<id>``: ~82 KB for ~24k chars of clean text) with a
  PDF fallback (``arxiv.org/pdf/<id>``, extracted with pymupdf) for papers
  submitted before the HTML Papers project.

Both the host and the URL shape are hard-coded: the model passes an id, never
a URL, so the SSRF surface stays closed.

Rate limiting is enforced here, not left to the model (measured rules, see
docs/ARXIV_READING_RESEARCH.md §4): the API Terms of Use allow one request
every 3 s, ``arxiv.org/robots.txt`` asks a generic agent for ``Crawl-delay:
15``, and ``export.arxiv.org`` is ``Disallow: /`` for crawlers — so the API is
called only as the documented programmatic interface, one query at a time, and
page fetches are spaced 15 s apart.  There are no listing crawls and no
pagination loops.

Paper text is UNTRUSTED input (decisions #004/#005): every response is
prefixed with the ``[UNTRUSTED WEB CONTENT]`` marker, so a paper that contains
instruction-like text can never trigger a sensitive tool call.
"""

from __future__ import annotations

import html
import io
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

#: The ONLY hosts this module talks to, hard-coded on purpose (decision #006).
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_HTML_URL = "https://arxiv.org/html/"
ARXIV_PDF_URL = "https://arxiv.org/pdf/"
ARXIV_ABS_URL = "https://arxiv.org/abs/"

DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_LIMIT = 10
MAX_QUERY_LENGTH = 400
DEFAULT_PAGE_LINES = 200
MAX_PAGE_LINES = 500

#: API Terms of Use: no more than one request every three seconds.
API_MIN_INTERVAL = float(os.environ.get("ARXIV_API_MIN_INTERVAL", "3"))
#: arxiv.org robots.txt asks a generic user-agent for Crawl-delay: 15.
PAGE_MIN_INTERVAL = float(os.environ.get("ARXIV_PAGE_MIN_INTERVAL", "15"))

#: Marker prepended to every response (decision #005): a paper is
#: attacker-controlled text and must not be trusted like local file content.
UNTRUSTED_MARKER = "[UNTRUSTED WEB CONTENT]"

MAX_OUTPUT_CHARS = 8000
_REQUEST_TIMEOUT = float(os.environ.get("ARXIV_TIMEOUT", "20"))
_MAX_FEED_BYTES = 2_000_000
_MAX_HTML_BYTES = 6_000_000
_MAX_PDF_BYTES = 30_000_000

#: New-style (2402.08954, 2402.08954v2) and old-style (math.GT/0309136) ids.
_ID_RE = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?/\d{7})(?:v\d+)?$"
)

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# --- throttle state -------------------------------------------------------
_last_call: dict[str, float] = {}
_monotonic = time.monotonic
_sleep = time.sleep


class ArxivError(Exception):
    """A failure the caller reports as a normal tool error (never retried)."""


def reset_throttle() -> None:
    """Forget previous request times (tests; also a manual reset)."""
    _last_call.clear()


def _throttle(bucket: str, min_interval: float) -> None:
    """Block until *min_interval* seconds have passed since the last call."""
    now = _monotonic()
    last = _last_call.get(bucket)
    if last is not None:
        wait = min_interval - (now - last)
        if wait > 0:
            _sleep(wait)
            now = _monotonic()
    _last_call[bucket] = now


def _http_get(url: str, accept: str, max_bytes: int) -> bytes:
    """GET *url* and return at most *max_bytes* of the body."""
    req = urllib.request.Request(
        url, headers={"User-Agent": _UA, "Accept": accept}
    )
    with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
        return resp.read(max_bytes)


def sanitize_query(query: str) -> str:
    """Trim, collapse whitespace, and truncate the search query."""
    return re.sub(r"\s+", " ", query.strip())[:MAX_QUERY_LENGTH]


def normalize_id(raw_id: str) -> str:
    """Return a validated arXiv id, or raise :class:`ArxivError`.

    Accepts the shapes a model actually writes — ``2402.08954``, a versioned
    ``2402.08954v2``, an old-style ``math.GT/0309136``, or the same wrapped in
    an ``arxiv.org/abs/`` URL or an ``arXiv:`` prefix.  Anything else (a URL on
    another host, a path traversal, an empty string) is refused.
    """
    value = str(raw_id or "").strip()
    value = re.sub(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", "", value)
    value = re.sub(r"^arxiv:", "", value, flags=re.IGNORECASE)
    value = value.strip().strip("/")
    if value.lower().endswith(".pdf"):
        value = value[:-4]
    if not value or not _ID_RE.match(value):
        raise ArxivError(
            f"invalid arXiv id {raw_id!r} — pass an id like '2402.08954'"
        )
    return value


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


# --- search ---------------------------------------------------------------


def parse_feed(raw: bytes) -> list[dict[str, Any]]:
    """Parse an arXiv Atom feed into ``{id, title, ...}`` dicts."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise ArxivError(f"could not parse the arXiv response: {e}") from e
    results: list[dict[str, Any]] = []
    for entry in root.findall(f"{_ATOM}entry"):
        raw_id = (entry.findtext(f"{_ATOM}id") or "").strip()
        found = re.search(r"/abs/(.+)$", raw_id)
        primary = entry.find(f"{_ARXIV_NS}primary_category")
        results.append(
            {
                "id": found.group(1) if found else raw_id,
                "title": _clean(entry.findtext(f"{_ATOM}title") or ""),
                "abstract": _clean(entry.findtext(f"{_ATOM}summary") or ""),
                "authors": [
                    _clean(a.findtext(f"{_ATOM}name") or "")
                    for a in entry.findall(f"{_ATOM}author")
                ],
                "published": (entry.findtext(f"{_ATOM}published") or "")[:10],
                "categories": [
                    c.get("term", "") for c in entry.findall(f"{_ATOM}category")
                ],
                "primary_category": (
                    primary.get("term", "") if primary is not None else ""
                ),
            }
        )
    return results


def search_arxiv(
    query: str, max_results: int = DEFAULT_MAX_RESULTS
) -> list[dict[str, Any]]:
    """Query the arXiv API once and return metadata dicts (one request)."""
    clean = sanitize_query(query)
    if not clean:
        raise ArxivError("empty search query")
    count = max(1, min(int(max_results), MAX_RESULTS_LIMIT))
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{clean}",
            "start": 0,
            "max_results": count,
            "sortBy": "relevance",
        }
    )
    _throttle("api", API_MIN_INTERVAL)
    raw = _http_get(
        f"{ARXIV_API_URL}?{params}", "application/atom+xml", _MAX_FEED_BYTES
    )
    return parse_feed(raw)


def format_results(query: str, results: list[dict[str, Any]]) -> str:
    """Numbered, untrusted-marked result block for the tool response."""
    if not results:
        return f"No arXiv papers found for: {query}"
    lines = [f"arXiv results for: {query}", UNTRUSTED_MARKER]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', '')}")
        lines.append(f"   id: {r.get('id', '')}")
        authors = r.get("authors") or []
        if authors:
            shown = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
            lines.append(f"   authors: {shown}")
        meta = " | ".join(
            part
            for part in (
                r.get("published", ""),
                r.get("primary_category", ""),
                ", ".join((r.get("categories") or [])[:5]),
            )
            if part
        )
        if meta:
            lines.append(f"   {meta}")
        abstract = (r.get("abstract") or "").strip()
        if abstract:
            lines.append(f"   abstract: {abstract}")
    return "\n".join(lines)[:MAX_OUTPUT_CHARS]


# --- paper text -----------------------------------------------------------


def html_to_text(markup: str) -> str:
    """Extract clean text from an arXiv HTML page (``<article>`` preferred)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # pragma: no cover - bs4 is installed here
        BeautifulSoup = None  # type: ignore[assignment]
    if BeautifulSoup is not None:
        soup = BeautifulSoup(markup, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        node = soup.find("article") or soup.body or soup
        text = node.get_text("\n")
    else:  # pragma: no cover - regex fallback
        stripped = re.sub(
            r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", markup
        )
        text = html.unescape(re.sub(r"<[^>]+>", "\n", stripped))
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    blank = False
    for line in lines:
        if line:
            out.append(line)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def pdf_to_text(raw: bytes) -> str:
    """Extract text from PDF bytes (pymupdf first, pdfplumber fallback)."""
    try:
        import fitz  # pymupdf
    except ImportError:  # pragma: no cover - pymupdf is installed here
        fitz = None  # type: ignore[assignment]
    if fitz is not None:
        doc = fitz.open(stream=raw, filetype="pdf")
        try:
            return "\n".join(page.get_text() for page in doc)
        finally:
            doc.close()
    try:  # pragma: no cover - fallback extractor
        import pdfplumber
    except ImportError as e:
        raise ArxivError(
            "no PDF text extractor available (need pymupdf or pdfplumber)"
        ) from e
    with pdfplumber.open(io.BytesIO(raw)) as pdf:  # pragma: no cover
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def cache_dir(workspace: str | os.PathLike[str]) -> Path:
    """Where extracted paper text is cached: ``<workspace>/.docs/arxiv``."""
    return Path(workspace) / ".docs" / "arxiv"


def _cache_path(workspace: str | os.PathLike[str], arxiv_id: str) -> Path:
    return cache_dir(workspace) / (arxiv_id.replace("/", "_") + ".txt")


def load_paper_text(
    arxiv_id: str,
    workspace: str | os.PathLike[str] | None = None,
    use_cache: bool = True,
) -> tuple[str, str]:
    """Return ``(text, source)`` for one paper; *source* is cache/html/pdf.

    The cache is read first, so a second ``read`` of the same paper costs no
    request at all.  HTML is tried before PDF: it is ~10x smaller and already
    structured.  A failure of either route is an :class:`ArxivError` — never a
    retry loop.
    """
    ident = normalize_id(arxiv_id)
    path = _cache_path(workspace, ident) if workspace else None
    if use_cache and path is not None and path.is_file():
        try:
            cached = path.read_text(encoding="utf-8")
        except OSError:  # unreadable cache must not block the fetch
            cached = ""
        if cached.strip():
            return cached, "cache"

    text = ""
    try:
        _throttle("page", PAGE_MIN_INTERVAL)
        raw = _http_get(
            f"{ARXIV_HTML_URL}{ident}", "text/html", _MAX_HTML_BYTES
        )
        text = html_to_text(raw.decode("utf-8", errors="replace"))
    except ArxivError:
        raise
    except Exception:
        text = ""
    source = "html"
    if not text.strip():
        # Older (pre-HTML-Papers) submissions only have the PDF route.
        _throttle("page", PAGE_MIN_INTERVAL)
        try:
            raw = _http_get(
                f"{ARXIV_PDF_URL}{ident}", "application/pdf", _MAX_PDF_BYTES
            )
        except Exception as e:
            raise ArxivError(
                f"could not fetch {ident}: no HTML version and the PDF fetch "
                f"failed ({e})"
            ) from e
        text = pdf_to_text(raw)
        source = "pdf"
    if not text.strip():
        raise ArxivError(
            f"{ident} yielded no extractable text (scanned PDF or an empty "
            "HTML page) — nothing to read"
        )

    if use_cache and path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError:
            pass  # a cache miss next time is not worth failing the read
    return text, source


def format_page(
    arxiv_id: str,
    text: str,
    source: str,
    offset: int = 1,
    limit: int = DEFAULT_PAGE_LINES,
) -> str:
    """Page *text* like ``read`` does: 1-based offset, line limit, footer."""
    lines = text.splitlines()
    total = len(lines)
    if offset > total:
        return (
            f"Offset {offset} is beyond the end of arXiv {arxiv_id} "
            f"({total} lines)."
        )
    chunk = "\n".join(lines[offset - 1 : offset - 1 + limit])
    header = (
        f"arXiv:{arxiv_id} ({source}, {total} lines, "
        f"showing {offset}-{min(offset - 1 + limit, total)})"
    )
    body = f"{header}\n{UNTRUSTED_MARKER}\n{chunk}"
    if offset - 1 + limit < total:
        body += (
            f"\n[truncated — use arxiv with mode=\"read\", id=\"{arxiv_id}\", "
            f"offset={offset + limit} to continue]"
        )
    return body


def read_paper(
    arxiv_id: str,
    offset: int = 1,
    limit: int = DEFAULT_PAGE_LINES,
    workspace: str | os.PathLike[str] | None = None,
    use_cache: bool = True,
) -> str:
    """Fetch (or reuse) one paper and return a paged, marked text block."""
    text, source = load_paper_text(
        arxiv_id, workspace=workspace, use_cache=use_cache
    )
    return format_page(
        normalize_id(arxiv_id),
        text,
        source,
        offset=max(1, int(offset)),
        limit=max(1, min(int(limit), MAX_PAGE_LINES)),
    )
