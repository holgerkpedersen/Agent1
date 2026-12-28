"""Guard for the ``linkedin-job-apply`` skill and its target ledger.

The skill is the runbook for "find N jobs and apply for them" requests. Three
things must hold, or the runbook is dead weight:

1. It loads through the real discovery path (bad frontmatter = silent skip).
2. It actually TRIGGERS on the phrasing of such a request.
3. The ledger it points at exists and documents every row with a real URL.

Parsing helpers in ``skills/linkedin-job-apply/search_jobs.py`` are exercised
on inline card markup: the LinkedIn guest pages wrap card fields over several
lines, and a non-DOTALL regex silently produced empty titles/companies.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from agent_core.skills import (
    discover_skills,
    match_skills_for_input,
    read_skill,
    skill_index_block,
)

WORKSPACE = Path(__file__).resolve().parent.parent
SKILL_DIR = WORKSPACE / "skills" / "linkedin-job-apply"


def _load_search_module():
    """Import the skill's helper module from its file (it is not a package)."""
    path = SKILL_DIR / "search_jobs.py"
    spec = importlib.util.spec_from_file_location("search_jobs_under_test", path)
    assert spec and spec.loader, f"{path} not importable"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def search_jobs():
    return _load_search_module()


# ---------------------------------------------------------------------------
# Discovery, index, trigger
# ---------------------------------------------------------------------------


def test_skill_is_discovered() -> None:
    names = {skill.name for skill in discover_skills(WORKSPACE)}
    assert "linkedin-job-apply" in names, "linkedin-job-apply skipped by discovery"


def test_skill_indexed_and_short_description() -> None:
    skills = discover_skills(WORKSPACE)
    by_name = {skill.name: skill for skill in skills}
    skill = by_name["linkedin-job-apply"]
    assert skill.description.strip()
    assert "linkedin" in skill.tags
    assert "- linkedin-job-apply — " in skill_index_block(skills)


@pytest.mark.parametrize(
    "text",
    [
        "find 3 new or existing jobs to apply for and make a skill for applying "
        "jobs via linkedin in this workspace",
        "apply for this job on linkedin",
        "is this linkedin job posting still open?",
        "I need a cover letter for a job application",
        "find job postings to apply for in Denmark",
    ],
)
def test_skill_triggers_on_job_application_requests(text: str) -> None:
    matched = match_skills_for_input(discover_skills(WORKSPACE), text)
    assert "linkedin-job-apply" in [skill.name for skill in matched], (
        f"no linkedin-job-apply hint for {text!r}"
    )


def test_skill_body_pages_cleanly_and_covers_the_safety_rules() -> None:
    page = read_skill(WORKSPACE, "linkedin-job-apply", offset=1, limit=400)
    assert page.skill.name == "linkedin-job-apply"
    assert not page.body_truncated, "runbook must fit in a single read_skill call"
    body = page.text
    for token in (
        "No fabricated listings",
        "Never auto-submit",
        "429",
        "search_jobs.py",
        "docs/job-targets.md",
        "Cookie",
    ):
        assert token in body, f"runbook does not document {token!r}"


# ---------------------------------------------------------------------------
# Card / posting parsing (the DOTALL regression)
# ---------------------------------------------------------------------------

CARD_HTML = """
<li>
  <div class="base-search-card job-search-card"
       data-entity-urn="urn:li:jobPosting:4505180262">
    <a class="base-card__full-link"
       href="https://dk.linkedin.com/jobs/view/ai-engineer-at-tryg-4505180262?position=1">
      <span class="sr-only">
        AI Engineer - Claims AI
      </span>
    </a>
    <div class="base-search-card__info">
      <h3 class="base-search-card__title">
        AI Engineer - Claims AI, Nordic AI Hub
      </h3>
      <h4 class="base-search-card__subtitle">
        <a class="hidden-nested-link"
           href="https://dk.linkedin.com/company/tryg">
          Tryg
        </a>
      </h4>
      <div class="base-search-card__metadata">
        <span class="job-search-card__location">
          Ballerup
        </span>
        <time class="job-search-card__listdate" datetime="2026-12-22"></time>
      </div>
      <div class="job-posting-benefits text-sm">
        <span class="job-posting-benefits__text">
          Rekrutterer aktivt
        </span>
      </div>
    </div>
  </div>
</li>
"""


def test_card_fields_survive_multi_line_markup(search_jobs) -> None:
    """Fields wrap over several lines — non-DOTALL regexes returned "" here."""
    import re as _re

    chunk = _re.split(r"<li\s*>", CARD_HTML)[1]
    strip = search_jobs.strip_tags
    first = search_jobs._first
    title = strip(first(chunk, r"base-search-card__title[^>]*>(.*?)</", _re.S))
    company = strip(first(chunk, r"hidden-nested-link[^>]*>(.*?)</", _re.S))
    location = strip(
        first(chunk, r"job-search-card__location[^>]*>(.*?)</", _re.S)
    )
    badge = strip(
        first(chunk, r"job-posting-benefits__text[^>]*>(.*?)</", _re.S)
    )
    assert title == "AI Engineer - Claims AI, Nordic AI Hub"
    assert company == "Tryg"
    assert location == "Ballerup"
    assert badge == "Rekrutterer aktivt"


def test_card_and_detail_dataclasses_carry_the_fields(search_jobs) -> None:
    card = search_jobs.JobCard(
        url="https://dk.linkedin.com/jobs/view/x-1",
        title="AI Engineer",
        company="Tryg",
        location="Ballerup",
        posted="2026-12-22",
        badge="Rekrutterer aktivt",
    )
    assert card.badge == "Rekrutterer aktivt"
    assert search_jobs.JobCard.__dataclass_fields__["badge"].default == ""

    job = search_jobs.JobDetail(url="https://dk.linkedin.com/jobs/view/x-1")
    assert job.closed is False
    assert job.ats_hosts == []


def test_closed_markers_cover_the_linkedin_wording(search_jobs) -> None:
    joined = " ".join(search_jobs.CLOSED_MARKERS).lower()
    assert "no longer accepting applications" in joined


def test_no_real_network_call_in_tests(monkeypatch, search_jobs) -> None:
    """Guard: the tests above must stay hermetic.

    ``fetch`` is the only network entry point; assert it is patchable and that
    a 404-raising call is surfaced rather than swallowed into an empty result.
    """

    def boom(*_args, **_kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(search_jobs, "fetch", boom)
    with pytest.raises(RuntimeError):
        search_jobs.detail("https://dk.linkedin.com/jobs/view/x-1")


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


def test_ledger_exists_with_three_targets_and_real_urls() -> None:
    ledger = WORKSPACE / "docs" / "job-targets.md"
    assert ledger.is_file(), "docs/job-targets.md is missing"
    text = ledger.read_text(encoding="utf-8")
    urls = [
        line.split(":", 1)[1].strip()
        for line in text.splitlines()
        if line.startswith("- URL:")
    ]
    assert len(urls) == 3, f"expected 3 ledger targets, found {len(urls)}"
    for url in urls:
        assert url.startswith("https://dk.linkedin.com/jobs/view/"), url
    assert "status" in text.lower()
    assert "to-apply" in text
