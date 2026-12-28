"""LinkedIn public (guest) job search + posting detail — no login required.

Used by the ``linkedin-job-apply`` skill. Both endpoints are the pages a
logged-out browser sees, so they need no credentials; they DO need a browser
``User-Agent`` (urllib's default is answered with an empty body) and they
rate-limit hard (HTTP 429 after a few fast requests), hence the backoff.

Usage (PowerShell; do not hand-roll one-liners, quotes get mangled):

    python skills/linkedin-job-apply/search_jobs.py search --keywords "AI Engineer"
    python skills/linkedin-job-apply/search_jobs.py detail <linkedin-job-url>
    python skills/linkedin-job-apply/search_jobs.py search --keywords "AI Engineer" ^
        --json
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}

SEARCH_URL = "https://dk.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
#: Markers that mean the posting is gone or closed to new applicants.
CLOSED_MARKERS = ("no longer accepting applications", "this job is no longer")
#: Applicant-tracking hosts that appear in posting text as an external apply path.
ATS_HOSTS = (
    "hire.trakstar.com",
    "greenhouse.io",
    "lever.co",
    "smartrecruiters.com",
    "workday.com",
    "myworkdayjobs.com",
    "teamtailor.com",
    "recruitee.com",
)

#: Seconds to wait after a 429, multiplied by the attempt number.
BACKOFF_SECONDS = 10


def fetch(url: str, *, retries: int = 3, timeout: int = 30) -> str:
    """GET *url* with a browser UA, backing off on HTTP 429."""
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429 and attempt < retries:
                time.sleep(BACKOFF_SECONDS * attempt)
                continue
            raise
        except urllib.error.URLError as exc:
            last = exc
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise
    raise RuntimeError(f"failed to fetch {url}: {last}")


def strip_tags(raw: str) -> str:
    """HTML fragment -> single-spaced plain text."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(raw))).strip()


@dataclass
class JobCard:
    """One search-result card."""

    url: str
    title: str
    company: str
    location: str
    posted: str  # YYYY-MM-DD, from the card's datetime attribute
    badge: str = ""  # e.g. "Rekrutterer aktivt" (actively recruiting)


@dataclass
class JobDetail:
    """One posting detail page."""

    url: str
    title: str = ""
    company_page: str = ""
    closed: bool = False
    age: str = ""
    applicants: str = ""
    apply_redirect: str = ""
    ats_hosts: list[str] = field(default_factory=list)
    description: str = ""


def search(keywords: str, location: str = "Denmark", pages: int = 1) -> list[JobCard]:
    """Search guest listings; *pages* pages of 10 cards each."""
    cards: list[JobCard] = []
    seen: set[str] = set()
    for page in range(pages):
        query = urllib.parse.urlencode(
            {"keywords": keywords, "location": location, "start": page * 10}
        )
        body = fetch(f"{SEARCH_URL}?{query}")
        for chunk in re.split(r"<li\s*>", body)[1:]:
            link = re.search(
                r'href="(https://[a-z.]*linkedin\.com/jobs/view/[^"?]+)', chunk
            )
            if not link or link.group(1) in seen:
                continue
            seen.add(link.group(1))
            cards.append(
                JobCard(
                    url=link.group(1),
                    title=strip_tags(
                        _first(chunk, r"base-search-card__title[^>]*>(.*?)</", re.S)
                    ),
                    company=strip_tags(
                        _first(chunk, r"hidden-nested-link[^>]*>(.*?)</", re.S)
                    ),
                    location=strip_tags(
                        _first(
                            chunk, r"job-search-card__location[^>]*>(.*?)</", re.S
                        )
                    ),
                    posted=_first(chunk, r'datetime="([^"]+)"'),
                    badge=strip_tags(
                        _first(
                            chunk,
                            r"job-posting-benefits__text[^>]*>(.*?)</",
                            re.S,
                        )
                    ),
                )
            )
        if page + 1 < pages:
            time.sleep(BACKOFF_SECONDS)
    return cards


def detail(url: str) -> JobDetail:
    """Fetch and parse one posting page."""
    page = fetch(url)
    body = _first(page, r'show-more-less-html__markup[^>]*>(.*?)</div>', flags=re.S)
    description = strip_tags(body)
    lowered = page.lower()
    company = _first(page, r'href="(https://[a-z.]*linkedin\.com/company/[^"?]+)')
    title = _first(page, r"<title>(.*?)</title>", flags=re.S)
    return JobDetail(
        url=url,
        title=strip_tags(title).split("|")[0].strip(),
        company_page=company,
        closed="404" in title or any(m in lowered for m in CLOSED_MARKERS),
        age=strip_tags(
            _first(page, r'posted-time-ago__text[^>]*>(.*?)</', flags=re.S)
        ),
        applicants=strip_tags(
            _first(page, r'num-applicants__caption[^>]*>(.*?)</', flags=re.S)
        ),
        apply_redirect=_extract_apply(page),
        ats_hosts=[host for host in ATS_HOSTS if host in lowered],
        description=description,
    )


def _first(text: str, pattern: str, flags: int = 0) -> str:
    match = re.search(pattern, text, flags)
    return match.group(1) if match else ""


def _extract_apply(page: str) -> str:
    """The apply anchor on a public posting page (a signup redirect, usually)."""
    for pattern in (
        r'data-tracking-control-name="public_jobs_apply-link[^"]*"'
        r'[^>]{0,400}?href="([^"]+)"',
        r'href="(https://[^"]*offsite[^"]*)"',
    ):
        found = _first(page, pattern)
        if found:
            return html.unescape(found)
    return ""


def _print_cards(cards: list[JobCard]) -> None:
    for card in cards:
        print(
            f"{card.posted:10}  {card.company[:26]:26}  {card.title[:46]:46}  "
            f"{card.location[:22]}"
            f"{'  [' + card.badge + ']' if card.badge else ''}"
        )
        print(f"            {card.url}")


def _print_detail(job: JobDetail) -> None:
    state = "CLOSED" if job.closed else "open"
    print(f"{job.title}  [{state}]")
    print(f"  url        : {job.url}")
    print(f"  company    : {job.company_page}")
    print(f"  age        : {job.age}   applicants: {job.applicants}")
    print(f"  apply      : {job.apply_redirect or 'none on public page'}")
    print(f"  ats        : {', '.join(job.ats_hosts) or 'none named'}")
    print(f"  description: {job.description[:800]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    find = sub.add_parser("search", help="search public job cards")
    find.add_argument("--keywords", required=True)
    find.add_argument("--location", default="Denmark")
    find.add_argument("--pages", type=int, default=1)
    find.add_argument("--json", action="store_true", help="emit JSON")

    look = sub.add_parser("detail", help="parse one posting page")
    look.add_argument("url")
    look.add_argument("--json", action="store_true", help="emit JSON")

    args = parser.parse_args(argv)
    try:
        if args.command == "search":
            cards = search(args.keywords, args.location, args.pages)
            if args.json:
                rows = [asdict(c) for c in cards]
                print(json.dumps(rows, ensure_ascii=False, indent=1))
            else:
                _print_cards(cards)
            return 0
        job = detail(args.url)
        if args.json:
            print(json.dumps(asdict(job), ensure_ascii=False, indent=1))
        else:
            _print_detail(job)
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code} for {exc.url} — 429 means slow down, 404 means closed.")
        return 1
    except urllib.error.URLError as exc:
        print(f"network error: {exc.reason}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
