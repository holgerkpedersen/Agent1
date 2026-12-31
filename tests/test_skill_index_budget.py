"""Tests for the always-resident skill-index cost meter (arXiv 2609.35692).

The index block is injected into EVERY system prompt while skill bodies only
enter context through an explicit ``read_skill`` call.  These tests pin the
measurement (token cost, overflow, description share) and the
advertised-vs-loaded hit-rate counters that make the invisible per-turn tax
visible in the ``perf`` view.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.skills import (
    MAX_INDEX_CHARS,
    SKILLS_DIRNAME,
    SKILL_FILENAME,
    Skill,
    estimate_index_tokens,
    reset_skill_usage_stats,
    record_skill_advertised,
    record_skill_loaded,
    skill_index_block,
    skill_index_budget,
    skill_usage_stats,
    skill_usage_stats_compact,
    workspace_index_budget,
)


@pytest.fixture(autouse=True)
def _clean_counters():
    """Every test starts and ends with empty advertised/loaded counters."""
    reset_skill_usage_stats()
    yield
    reset_skill_usage_stats()


def _skill(name: str, description: str = "Does a thing.", when: str | None = None):
    return Skill(
        name=name,
        description=description,
        when_to_use=when,
        tags=(),
        path=Path("/fake/skills") / name / SKILL_FILENAME,
    )


def _write_skill(root: Path, name: str, description: str = "Does a thing.") -> None:
    skill_dir = root / SKILLS_DIRNAME / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / SKILL_FILENAME).write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# Body\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Token estimate
# ---------------------------------------------------------------------------


def test_estimate_index_tokens_empty_is_zero():
    assert estimate_index_tokens("") == 0


def test_estimate_index_tokens_never_zero_for_text():
    # An English index must not be reported as free.
    assert estimate_index_tokens("a") >= 1


def test_estimate_index_tokens_matches_prose_ratio():
    text = "x" * 400
    assert estimate_index_tokens(text) == 100


# ---------------------------------------------------------------------------
# Index budget
# ---------------------------------------------------------------------------


def test_skill_index_budget_measures_the_block_that_is_injected():
    skills = [_skill("alpha", "First skill."), _skill("beta", "Second skill.")]
    budget = skill_index_budget(skills)
    block = skill_index_block(skills)

    assert budget["skills"] == 2
    assert budget["listed"] == 2
    assert budget["omitted"] == 0
    assert budget["overflow"] is False
    assert budget["chars"] == len(block)
    assert budget["tokens"] == estimate_index_tokens(block)
    assert budget["budget_chars"] == MAX_INDEX_CHARS


def test_skill_index_budget_reports_description_share():
    fat = skill_index_budget([_skill("alpha", "A" * 200), _skill("beta", "B" * 200)])
    thin = skill_index_budget([_skill("alpha", "A"), _skill("beta", "B")])

    assert fat["description_chars"] > 0
    # Descriptions dominate an index made only of name + description lines,
    # and the share really tracks how verbose the descriptions are.
    assert fat["description_share_pct"] > 40.0
    assert fat["description_share_pct"] > thin["description_share_pct"]


def test_skill_index_budget_counts_descriptions_of_listed_skills_only():
    skills = [_skill(f"s{i}", "D" * 400) for i in range(12)]
    budget = skill_index_budget(skills)

    assert budget["overflow"] is True
    assert budget["omitted"] > 0
    assert budget["listed"] == budget["skills"] - budget["omitted"]
    assert budget["chars"] <= MAX_INDEX_CHARS


def test_skill_index_budget_pct_of_window_requires_a_window():
    skills = [_skill("alpha")]
    assert skill_index_budget(skills)["pct_of_window"] is None
    assert skill_index_budget(skills, context_window=0)["pct_of_window"] is None
    pct = skill_index_budget(skills, context_window=200_000)["pct_of_window"]
    assert pct is not None and 0 < pct < 1.0


def test_skill_index_budget_handles_no_skills():
    budget = skill_index_budget([])
    assert budget["skills"] == 0
    assert budget["chars"] == 0
    assert budget["tokens"] == 0
    assert budget["description_share_pct"] == 0.0
    assert budget["overflow"] is False


# ---------------------------------------------------------------------------
# Workspace measurement
# ---------------------------------------------------------------------------


def test_workspace_index_budget_measures_skills_on_disk(tmp_path):
    _write_skill(tmp_path, "alpha", "First skill.")
    _write_skill(tmp_path, "beta", "Second skill.")

    budget = workspace_index_budget(tmp_path)

    assert budget["skills"] == 2
    assert budget["listed"] == 2
    assert budget["chars"] > 0
    assert budget["tokens"] > 0


def test_workspace_index_budget_of_missing_workspace_is_empty_not_fatal(tmp_path):
    # No skills/ dir at all: a report of "0 skills" is wrong, "" is honest.
    budget = workspace_index_budget(tmp_path / "does-not-exist")
    assert budget["skills"] == 0
    assert budget["chars"] == 0


# ---------------------------------------------------------------------------
# Advertised / loaded counters
# ---------------------------------------------------------------------------


def test_record_and_report_advertised_vs_loaded():
    record_skill_advertised("alpha")
    record_skill_advertised("alpha")
    record_skill_loaded("alpha")

    stats = skill_usage_stats()
    assert stats["skills"]["alpha"] == {
        "advertised": 2,
        "loaded": 1,
        "load_rate_pct": 50.0,
    }
    assert stats["total_advertised"] == 2
    assert stats["total_loaded"] == 1
    assert stats["advertised_unloaded"] == []


def test_advertised_never_loaded_is_the_pure_tax():
    record_skill_advertised("alpha")
    record_skill_advertised("noisy")

    stats = skill_usage_stats()
    # Both were only advertised and never loaded — both are pure tax.
    assert stats["advertised_unloaded"] == ["alpha", "noisy"]
    assert stats["skills"]["noisy"]["load_rate_pct"] == 0.0


def test_a_loaded_skill_leaves_the_pure_tax_list():
    record_skill_advertised("alpha")
    record_skill_advertised("noisy")
    record_skill_loaded("alpha")

    assert skill_usage_stats()["advertised_unloaded"] == ["noisy"]


def test_loaded_without_advertisement_has_no_rate():
    # A skill loaded but never advertised means the matcher missed a trigger;
    # it must stay visible instead of being reported as a 0% hit rate.
    record_skill_loaded("beta")

    stats = skill_usage_stats()
    assert stats["skills"]["beta"]["load_rate_pct"] is None
    assert stats["advertised_unloaded"] == []


def test_record_ignores_empty_names():
    record_skill_advertised("")
    record_skill_advertised("   ")
    record_skill_loaded("")

    assert skill_usage_stats()["skills"] == {}


def test_reset_clears_the_counters():
    record_skill_advertised("alpha")
    record_skill_loaded("alpha")
    reset_skill_usage_stats()

    stats = skill_usage_stats()
    assert stats["skills"] == {}
    assert stats["total_advertised"] == 0
    assert stats["total_loaded"] == 0


def test_compact_stats_are_a_histogram_for_persistence():
    record_skill_advertised("perfect")
    record_skill_loaded("perfect")
    record_skill_advertised("missed")
    record_skill_loaded("unadvertised")

    compact = skill_usage_stats_compact()

    assert compact["skills"] == 3
    assert compact["total_advertised"] == 2
    assert compact["total_loaded"] == 2
    assert compact["advertised_unloaded"] == 1
    # 100% loaded -> the 100-125 bucket, 0% -> the 0-25 (pure tax) bucket,
    # and a skill that was loaded but never advertised stays visible.
    assert compact["load_rate_hist"] == {
        "0-25": 1,
        "100-125": 1,
        "never-advertised": 1,
    }


# ---------------------------------------------------------------------------
# perf view wiring
# ---------------------------------------------------------------------------


def test_skill_index_stats_returns_empty_without_a_workspace():
    from agent_core.commands.perf_cmd import _skill_index_stats

    assert _skill_index_stats(None) == {}
    assert _skill_index_stats("") == {}


def test_skill_index_stats_includes_usage_counters(tmp_path):
    from agent_core.commands.perf_cmd import _skill_index_stats

    _write_skill(tmp_path, "alpha")
    record_skill_advertised("alpha")

    stats = _skill_index_stats(str(tmp_path))

    assert stats["skills"] == 1
    assert stats["usage"]["total_advertised"] == 1
    assert stats["usage"]["advertised_unloaded"] == 1


def test_perf_prints_the_skill_index(tmp_path, capsys):
    from agent_core.commands.perf_cmd import PerfCommand

    _write_skill(tmp_path, "alpha", "Does a thing.")
    record_skill_advertised("alpha")

    PerfCommand._print_skill_index(str(tmp_path), None)

    out = capsys.readouterr().out
    assert "Skill index (always resident)" in out
    assert "1/1 listed" in out
    assert "tokens" in out
    assert "1 advertisements" in out


# ---------------------------------------------------------------------------
# The budget is the price of the index ONLY — a body is never loaded eagerly
# ---------------------------------------------------------------------------


def test_a_skill_body_is_never_loaded_eagerly(tmp_path):
    """The resident blocks carry names/descriptions; the body needs read_skill."""
    from agent_core.skills import (
        discover_skills,
        load_skill_index,
        read_skill,
        skill_hint_block,
    )

    body_sentence = "UNIQUE-BODY-SENTENCE-THAT-COSTS-TOKENS"
    skill_dir = tmp_path / SKILLS_DIRNAME / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / SKILL_FILENAME).write_text(
        "---\n"
        "name: demo\n"
        "description: Does a demo thing.\n"
        "when_to_use: when demoing\n"
        "---\n\n"
        f"# Body\n\n{body_sentence}\n",
        encoding="utf-8",
    )

    skills = discover_skills(tmp_path)
    assert [s.name for s in skills] == ["demo"]

    # Everything that is resident in the prompt is body-free.
    assert body_sentence not in skill_index_block(skills)
    assert body_sentence not in load_skill_index(tmp_path)
    assert body_sentence not in skill_hint_block(skills)

    # ... and the body arrives only through the explicit read_skill call.
    assert body_sentence in read_skill(tmp_path, "demo").text


def test_index_budget_is_smaller_than_the_body_it_omits(tmp_path):
    """The measured index cost must not scale with body length."""
    body = "word " * 5000
    skill_dir = tmp_path / SKILLS_DIRNAME / "big"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / SKILL_FILENAME).write_text(
        f"---\nname: big\ndescription: Big body.\n---\n\n{body}\n",
        encoding="utf-8",
    )

    budget = workspace_index_budget(tmp_path)

    assert budget["chars"] < len(body)
    assert budget["tokens"] < estimate_index_tokens(body)


def test_perf_prints_nothing_when_workspace_is_unknown(capsys):
    from agent_core.commands.perf_cmd import PerfCommand

    PerfCommand._print_skill_index(None, None)

    assert capsys.readouterr().out == ""
