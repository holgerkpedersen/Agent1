"""Regression: the /chat page must offer an explicit link back to the home page."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "chat.html"


def test_chat_page_links_to_home_page_by_name() -> None:
    html = PAGE.read_text(encoding="utf-8")
    links = re.findall(r'<a\s+class="back"\s+href="/">([^<]*)</a>', html)
    assert links, "chat.html must contain a back link to the home page (href='/')"
    assert any("Dashboard" in text for text in links), (
        "the home link must name the dashboard, got: %r" % links
    )
