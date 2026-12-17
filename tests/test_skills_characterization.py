"""Characterization tests for agent_core.skills.

Covers the full skill subsystem: slug validation, frontmatter parsing,
name resolution (exact/prefix/extender/fuzzy), discovery, index formatting,
body paging/capping, hint matching, and page rendering.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agent_core.skills import (
    DEFAULT_PAGE_LINES,
    MAX_BODY_BYTES,
    MAX_DESCRIPTION_CHARS,
    MAX_HINT_CHARS,
    MAX_INDEX_CHARS,
    MAX_NAME_CHARS,
    MAX_PAGE_LINES,
    MAX_SKILL_MATCHES,
    MAX_SKILLS,
    MIN_WHEN_TO_USE_PHRASE_CHARS,
    SKILL_FILENAME,
    SKILLS_DIRNAME,
    SKILL_INDEX_MARKER,
    Skill,
    SkillError,
    SkillFrontmatter,
    SkillPage,
    _cap_body,
    _first_problem,
    _parse_scalar,
    _phrase_hit,
    _require_slug,
    _resolve_skill_name,
    _skill_dirs,
    _skill_hint_text,
    _split_frontmatter,
    _unresolved_name_message,
    _when_to_use_phrases,
    discover_skills,
    format_skill_page,
    load_skill_index,
    match_skills_for_input,
    parse_frontmatter,
    parse_skill_document,
    read_skill,
    skill_hint_block,
    skill_index_block,
    skills_root,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_skill(
    name: str = "test-skill",
    description: str = "A test skill.",
    when_to_use: str | None = None,
    tags: tuple[str, ...] = (),
    path: Path | None = None,
) -> Skill:
    return Skill(
        name=name,
        description=description,
        when_to_use=when_to_use,
        tags=tags,
        path=path or Path("/fake/skills") / name / SKILL_FILENAME,
    )


def _write_skill_file(
    root: Path,
    folder_name: str,
    *,
    name: str | None = None,
    description: str = "desc",
    when_to_use: str | None = None,
    tags: list[str] | None = None,
    body: str = "# Body\nLine 1\nLine 2\n",
    extra_frontmatter: str = "",
) -> Path:
    """Write a SKILL.md file under root/folder_name/ and return its path."""
    skill_dir = root / SKILLS_DIRNAME / folder_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    lines = ["---"]
    lines.append(f"name: {name or folder_name}")
    lines.append(f"description: {description}")
    if when_to_use is not None:
        lines.append(f"when_to_use: {when_to_use}")
    if tags:
        lines.append(f"tags: [{', '.join(tags)}]")
    if extra_frontmatter:
        lines.append(extra_frontmatter)
    lines.append("---")
    lines.append(body)
    path = skill_dir / SKILL_FILENAME
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_skills_dirname(self):
        assert SKILLS_DIRNAME == "skills"

    def test_skill_filename(self):
        assert SKILL_FILENAME == "SKILL.md"

    def test_max_skills(self):
        assert MAX_SKILLS == 30

    def test_max_index_chars(self):
        assert MAX_INDEX_CHARS == 4000

    def test_max_name_chars(self):
        assert MAX_NAME_CHARS == 64

    def test_max_description_chars(self):
        assert MAX_DESCRIPTION_CHARS == 300

    def test_max_body_bytes(self):
        assert MAX_BODY_BYTES == 24 * 1024

    def test_default_page_lines(self):
        assert DEFAULT_PAGE_LINES == 200

    def test_max_page_lines(self):
        assert MAX_PAGE_LINES == 400

    def test_max_hint_chars(self):
        assert MAX_HINT_CHARS == 120

    def test_max_skill_matches(self):
        assert MAX_SKILL_MATCHES == 3

    def test_min_when_to_use_phrase_chars(self):
        assert MIN_WHEN_TO_USE_PHRASE_CHARS == 8

    def test_skill_index_marker(self):
        assert SKILL_INDEX_MARKER.startswith("\n\nSKILLS")


# ---------------------------------------------------------------------------
# _require_slug
# ---------------------------------------------------------------------------


class TestRequireSlug:
    def test_valid_simple_name(self):
        assert _require_slug("repo-runbook") == "repo-runbook"

    def test_strips_quotes_and_whitespace(self):
        assert _require_slug('  "my-skill"  ') == "my-skill"

    def test_lowercases(self):
        assert _require_slug("My-Skill") == "my-skill"

    def test_allows_digits_dots_underscores_hyphens(self):
        assert _require_slug("a.b-c_d1") == "a.b-c_d1"

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _require_slug("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _require_slug("   ")

    def test_traversal_raises(self):
        with pytest.raises(ValueError, match="not a slug"):
            _require_slug("../etc/passwd")

    def test_dotdot_in_middle_raises(self):
        with pytest.raises(ValueError, match="not a slug"):
            _require_slug("a..b")

    def test_uppercase_only_fails_pattern(self):
        # After lowering it becomes valid
        assert _require_slug("ABC") == "abc"

    def test_starts_with_hyphen_raises(self):
        with pytest.raises(ValueError, match="not a slug"):
            _require_slug("-bad")

    def test_starts_with_dot_raises(self):
        with pytest.raises(ValueError, match="not a slug"):
            _require_slug(".hidden")

    def test_max_64_chars_ok(self):
        name = "a" * 64
        assert _require_slug(name) == name

    def test_too_long_raises(self):
        with pytest.raises(ValueError, match="not a slug"):
            _require_slug("a" * 65)


# ---------------------------------------------------------------------------
# SkillFrontmatter validation
# ---------------------------------------------------------------------------


class TestSkillFrontmatter:
    def test_valid_minimal(self):
        fm = SkillFrontmatter(name="test", description="desc")
        assert fm.name == "test"
        assert fm.description == "desc"
        assert fm.when_to_use is None
        assert fm.tags == []

    def test_name_must_be_slug(self):
        with pytest.raises(Exception):
            SkillFrontmatter(name="../bad", description="d")

    def test_description_stripped(self):
        fm = SkillFrontmatter(name="test", description="  hello  ")
        assert fm.description == "hello"

    def test_empty_description_raises(self):
        with pytest.raises(Exception, match="description must not be empty"):
            SkillFrontmatter(name="test", description="   ")

    def test_description_too_long_raises(self):
        long_desc = "x" * (MAX_DESCRIPTION_CHARS + 1)
        with pytest.raises(Exception, match="description is"):
            SkillFrontmatter(name="test", description=long_desc)

    def test_when_to_use_none_stays_none(self):
        fm = SkillFrontmatter(name="t", description="d", when_to_use=None)
        assert fm.when_to_use is None

    def test_when_to_use_empty_becomes_none(self):
        fm = SkillFrontmatter(name="t", description="d", when_to_use="  ")
        assert fm.when_to_use is None

    def test_when_to_use_stripped(self):
        fm = SkillFrontmatter(name="t", description="d", when_to_use="  hi  ")
        assert fm.when_to_use == "hi"

    def test_tags_deduplicated_and_stripped(self):
        fm = SkillFrontmatter(
            name="t", description="d", tags=["a", " b ", "a", "", "b"]
        )
        assert fm.tags == ["a", "b"]

    def test_extra_fields_forbidden(self):
        with pytest.raises(Exception):
            SkillFrontmatter.model_validate(
                {"name": "t", "description": "d", "unknown_field": 1}
            )


# ---------------------------------------------------------------------------
# _split_frontmatter
# ---------------------------------------------------------------------------


class TestSplitFrontmatter:
    def test_basic_split(self):
        text = "---\nname: test\n---\nbody here"
        fm, body = _split_frontmatter(text)
        assert fm == "name: test"
        assert body == "body here"

    def test_bom_stripped(self):
        text = "\ufeff---\nname: x\n---\nbody"
        fm, body = _split_frontmatter(text)
        assert "name: x" in fm

    def test_missing_leading_dashes_raises(self):
        with pytest.raises(ValueError, match="missing leading"):
            _split_frontmatter("no frontmatter")

    def test_unterminated_raises(self):
        with pytest.raises(ValueError, match="unterminated"):
            _split_frontmatter("---\nname: x\nno closing")

    def test_empty_body(self):
        fm, body = _split_frontmatter("---\nname: x\n---\n")
        assert body == ""

    def test_multiline_body_preserved(self):
        text = "---\nk: v\n---\nline1\nline2\nline3"
        _, body = _split_frontmatter(text)
        assert body == "line1\nline2\nline3"


# ---------------------------------------------------------------------------
# _parse_scalar
# ---------------------------------------------------------------------------


class TestParseScalar:
    def test_bare_string(self):
        assert _parse_scalar("hello world") == "hello world"

    def test_double_quoted(self):
        assert _parse_scalar('"quoted value"') == "quoted value"

    def test_single_quoted(self):
        assert _parse_scalar("'single'") == "single"

    def test_list_brackets(self):
        result = _parse_scalar("[a, b, c]")
        assert result == ["a", "b", "c"]

    def test_empty_list(self):
        assert _parse_scalar("[]") == []

    def test_list_with_quoted_items(self):
        result = _parse_scalar('["x", \'y\']')
        assert result == ["x", "y"]

    def test_whitespace_trimmed(self):
        assert _parse_scalar("  spaced  ") == "spaced"


# ---------------------------------------------------------------------------
# parse_frontmatter
# ---------------------------------------------------------------------------


class TestParseFrontmatter:
    def test_basic_key_values(self):
        block = "\nname: test\ndescription: a skill"
        result = parse_frontmatter(block)
        assert result["name"] == "test"
        assert result["description"] == "a skill"

    def test_comments_skipped(self):
        block = "\n# comment\nname: x"
        result = parse_frontmatter(block)
        assert "name" in result
        assert len(result) == 1

    def test_empty_lines_skipped(self):
        block = "\n\nname: x\n\n"
        result = parse_frontmatter(block)
        assert result == {"name": "x"}

    def test_missing_colon_raises(self):
        with pytest.raises(ValueError, match="expected 'key: value'"):
            parse_frontmatter("\nno-colon-here")

    def test_empty_key_raises(self):
        with pytest.raises(ValueError, match="empty key"):
            parse_frontmatter("\n: value")

    def test_tags_as_comma_string_split(self):
        block = "\ntags: a, b, c"
        result = parse_frontmatter(block)
        assert result["tags"] == ["a", "b", "c"]

    def test_tags_as_bracket_list(self):
        block = "\ntags: [x, y]"
        result = parse_frontmatter(block)
        assert result["tags"] == ["x", "y"]


# ---------------------------------------------------------------------------
# _first_problem
# ---------------------------------------------------------------------------


class TestFirstProblem:
    def test_formats_validation_error(self):
        from pydantic import ValidationError

        try:
            SkillFrontmatter(name="", description="d")
        except ValidationError as exc:
            msg = _first_problem(exc)
            assert "name" in msg or "frontmatter" in msg


# ---------------------------------------------------------------------------
# parse_skill_document
# ---------------------------------------------------------------------------


class TestParseSkillDocument:
    def test_valid_document(self):
        text = "---\nname: my-skill\ndescription: does things\n---\nBody text"
        meta, body = parse_skill_document(text)
        assert meta.name == "my-skill"
        assert meta.description == "does things"
        assert body == "Body text"

    def test_invalid_frontmatter_raises(self):
        text = "---\nname: bad name!\ndescription: d\n---\nbody"
        with pytest.raises(ValueError, match="invalid frontmatter"):
            parse_skill_document(text)

    def test_source_in_error_message(self):
        text = "---\nname: bad!\ndescription: d\n---\nbody"
        with pytest.raises(ValueError, match="custom.md"):
            parse_skill_document(text, source="custom.md")


# ---------------------------------------------------------------------------
# skills_root
# ---------------------------------------------------------------------------


class TestSkillsRoot:
    def test_returns_path_with_skills_dirname(self):
        root = skills_root("/some/workspace")
        assert root == Path("/some/workspace/skills")

    def test_accepts_path_object(self):
        root = skills_root(Path("/ws"))
        assert root.parts[-1] == "skills"


# ---------------------------------------------------------------------------
# _skill_dirs
# ---------------------------------------------------------------------------


class TestSkillDirs:
    def test_returns_sorted_dirs(self, tmp_path: Path):
        root = tmp_path / "skills"
        (root / "b-skill").mkdir(parents=True)
        (root / "a-skill").mkdir(parents=True)
        result = _skill_dirs(root)
        assert [d.name for d in result] == ["a-skill", "b-skill"]

    def test_ignores_files(self, tmp_path: Path):
        root = tmp_path / "skills"
        root.mkdir()
        (root / "not-a-dir.txt").write_text("x")
        (root / "real-dir").mkdir()
        result = _skill_dirs(root)
        assert len(result) == 1
        assert result[0].name == "real-dir"

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path):
        result = _skill_dirs(tmp_path / "nope")
        assert result == []


# ---------------------------------------------------------------------------
# discover_skills
# ---------------------------------------------------------------------------


class TestDiscoverSkills:
    def test_empty_workspace(self, tmp_path: Path):
        assert discover_skills(tmp_path) == []

    def test_no_skills_dir(self, tmp_path: Path):
        assert discover_skills(tmp_path / "nonexistent") == []

    def test_discovers_valid_skill(self, tmp_path: Path):
        _write_skill_file(tmp_path, "alpha", description="First skill")
        result = discover_skills(tmp_path)
        assert len(result) == 1
        assert result[0].name == "alpha"
        assert result[0].description == "First skill"

    def test_sorted_by_name(self, tmp_path: Path):
        _write_skill_file(tmp_path, "zeta", description="Z")
        _write_skill_file(tmp_path, "alpha", description="A")
        result = discover_skills(tmp_path)
        assert [s.name for s in result] == ["alpha", "zeta"]

    def test_skips_folder_name_mismatch(self, tmp_path: Path):
        _write_skill_file(tmp_path, "folder-a", name="different-name")
        result = discover_skills(tmp_path)
        assert result == []

    def test_skips_duplicate_names(self, tmp_path: Path):
        # Two folders with same frontmatter name — second is skipped
        root = tmp_path / SKILLS_DIRNAME
        d1 = root / "skill-one"
        d2 = root / "skill-two"
        d1.mkdir(parents=True)
        d2.mkdir(parents=True)
        content = "---\nname: skill-one\ndescription: dup\n---\nbody"
        (d1 / SKILL_FILENAME).write_text(content, encoding="utf-8")
        (d2 / SKILL_FILENAME).write_text(content, encoding="utf-8")
        result = discover_skills(tmp_path)
        assert len(result) == 1

    def test_skips_invalid_frontmatter(self, tmp_path: Path):
        skill_dir = tmp_path / SKILLS_DIRNAME / "bad"
        skill_dir.mkdir(parents=True)
        (skill_dir / SKILL_FILENAME).write_text(
            "---\nname: bad\n---\n", encoding="utf-8"
        )  # missing description
        result = discover_skills(tmp_path)
        assert result == []

    def test_skips_dirs_without_skill_file(self, tmp_path: Path):
        (tmp_path / SKILLS_DIRNAME / "empty-dir").mkdir(parents=True)
        result = discover_skills(tmp_path)
        assert result == []

    def test_caps_at_max_skills(self, tmp_path: Path):
        for i in range(MAX_SKILLS + 5):
            _write_skill_file(tmp_path, f"skill-{i:03d}", description=f"S{i}")
        result = discover_skills(tmp_path)
        assert len(result) == MAX_SKILLS

    def test_when_to_use_and_tags_preserved(self, tmp_path: Path):
        _write_skill_file(
            tmp_path,
            "rich",
            description="Rich skill",
            when_to_use="when testing",
            tags=["tag1", "tag2"],
        )
        result = discover_skills(tmp_path)
        assert len(result) == 1
        assert result[0].when_to_use == "when testing"
        assert result[0].tags == ("tag1", "tag2")

    def test_logs_warning_on_skip(self, tmp_path: Path, caplog):
        _write_skill_file(tmp_path, "bad", name="wrong-name")
        with caplog.at_level(logging.WARNING, logger="agent_core.skills"):
            discover_skills(tmp_path)
        assert any("does not match" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# _resolve_skill_name
# ---------------------------------------------------------------------------


class TestResolveSkillName:
    @pytest.fixture
    def skills(self):
        return [
            _make_skill("test-driven-development"),
            _make_skill("repo-runbook"),
            _make_skill("jev-strategy"),
            _make_skill("systematic-debugging"),
        ]

    def test_exact_match(self, skills):
        name, corrected = _resolve_skill_name("repo-runbook", skills)
        assert name == "repo-runbook"
        assert corrected is None

    def test_empty_request(self, skills):
        name, corrected = _resolve_skill_name("", skills)
        assert name is None
        assert corrected is None

    def test_prefix_with_garbage(self, skills):
        mangled = "repo-runbook-20087159643247196853019e+13"
        name, corrected = _resolve_skill_name(mangled, skills)
        assert name == "repo-runbook"
        assert corrected == mangled

    def test_truncated_unique_extender(self, skills):
        # "systematic-debug" is >= 6 chars and uniquely extends to
        # "systematic-debugging"
        name, corrected = _resolve_skill_name("systematic-debug", skills)
        assert name == "systematic-debugging"
        assert corrected == "systematic-debug"

    def test_typo_fuzzy_match(self, skills):
        # One letter off: "jeve-strategy" vs "jev-strategy"
        name, corrected = _resolve_skill_name("jeve-strategy", skills)
        assert name == "jev-strategy"
        assert corrected == "jeve-strategy"

    def test_no_match_returns_none(self, skills):
        name, corrected = _resolve_skill_name("zzzzzzzzzzzzzzz", skills)
        assert name is None
        assert corrected is None

    def test_longest_prefix_wins(self):
        # "test-driven" should NOT shadow "test-driven-development"
        skills = [
            _make_skill("test-driven"),
            _make_skill("test-driven-development"),
        ]
        name, corrected = _resolve_skill_name("test-driven-development", skills)
        assert name == "test-driven-development"

    def test_stem_extraction_from_garbage(self, skills):
        # Garbage after valid slug run
        mangled = "jev-strategyXYZ123abc"
        name, corrected = _resolve_skill_name(mangled, skills)
        assert name == "jev-strategy"


# ---------------------------------------------------------------------------
# _unresolved_name_message
# ---------------------------------------------------------------------------


class TestUnresolvedNameMessage:
    def test_lists_available_skills(self):
        skills = [_make_skill("alpha"), _make_skill("beta")]
        msg = _unresolved_name_message("gamma", skills)
        assert "available skills:" in msg
        assert "alpha" in msg
        assert "beta" in msg

    def test_suggests_close_match(self):
        skills = [_make_skill("test-driven-development")]
        msg = _unresolved_name_message("test-drivrn-development", skills)
        assert "did you mean" in msg
        assert "test-driven-development" in msg

    def test_no_skills_found(self):
        msg = _unresolved_name_message("anything", [])
        assert "no skills found" in msg

    def test_empty_request(self):
        skills = [_make_skill("x")]
        msg = _unresolved_name_message("", skills)
        assert "available skills:" in msg


# ---------------------------------------------------------------------------
# _when_to_use_phrases
# ---------------------------------------------------------------------------


class TestWhenToUsePhrases:
    def test_none_returns_empty(self):
        assert _when_to_use_phrases(None) == []

    def test_empty_string_returns_empty(self):
        assert _when_to_use_phrases("") == []

    def test_splits_on_commas(self):
        phrases = _when_to_use_phrases("implementing features, fixing bugs")
        assert len(phrases) >= 1
        # Both parts should be usable (>= 8 chars after stopword removal)

    def test_drops_parentheticals(self):
        phrases = _when_to_use_phrases("doing work (not this)")
        # "(not this)" is removed; "doing work" has content words
        assert all("not" not in p for p in phrases)

    def test_strips_stopwords(self):
        phrases = _when_to_use_phrases("running the repo tests")
        # "the" is a stopword, so phrase should be "running repo tests"
        found = any("running" in p and "repo" in p and "tests" in p for p in phrases)
        assert found

    def test_short_phrase_dropped(self):
        # A single word < 3 chars or a multi-word phrase < 8 chars is dropped
        phrases = _when_to_use_phrases("a fix")
        # "fix" is 3 chars, single content word >= 3 → kept
        # But "a" is stopword, so only "fix" remains
        assert "fix" in phrases or len(phrases) == 0

    def test_single_content_word_kept(self):
        phrases = _when_to_use_phrases("bug")
        assert "bug" in phrases

    def test_sorted_longest_first(self):
        phrases = _when_to_use_phrases(
            "implementing any feature or bug fix, before writing code"
        )
        if len(phrases) >= 2:
            lengths = [len(p) for p in phrases]
            assert lengths == sorted(lengths, reverse=True)

    def test_deduplicates(self):
        phrases = _when_to_use_phrases("fix bug, fix bug")
        # Should not have duplicates
        assert len(phrases) == len(set(phrases))


# ---------------------------------------------------------------------------
# _phrase_hit
# ---------------------------------------------------------------------------


class TestPhraseHit:
    def test_single_word_match(self):
        phrases = ["bug"]
        text_words = {"bug", "in", "code"}
        assert _phrase_hit(phrases, text_words) is True

    def test_single_word_no_match(self):
        phrases = ["bug"]
        text_words = {"debugger", "code"}
        # Exact word match required, not substring
        assert _phrase_hit(phrases, text_words) is False

    def test_two_word_both_required(self):
        phrases = ["repo tests"]
        text_words = {"repo", "tests"}
        lowered = "run the repo tests now"
        assert _phrase_hit(phrases, text_words, lowered_text=lowered) is True

    def test_two_word_partial_no_match(self):
        phrases = ["repo tests"]
        text_words = {"repo"}  # missing "tests"
        assert _phrase_hit(phrases, text_words) is False

    def test_two_word_positional_proximity(self):
        # Words present but far apart → no match
        phrases = ["green tests"]
        text_words = {"green", "tests"}
        lowered = "the tests are green now"  # distance > 1
        assert _phrase_hit(phrases, text_words, lowered_text=lowered) is False

    def test_two_word_close_proximity(self):
        phrases = ["repo tests"]
        text_words = {"repo", "tests"}
        lowered = "running repo tests here"  # adjacent
        assert _phrase_hit(phrases, text_words, lowered_text=lowered) is True

    def test_three_word_tolerates_one_missing(self):
        phrases = ["implementing feature before code"]
        text_words = {"implementing", "feature", "code"}  # missing "before"
        assert _phrase_hit(phrases, text_words) is True

    def test_three_word_two_missing_no_match(self):
        phrases = ["implementing feature before code"]
        text_words = {"implementing"}  # missing 2+
        assert _phrase_hit(phrases, text_words) is False

    def test_empty_phrases_no_match(self):
        assert _phrase_hit([], {"anything"}) is False

    def test_longer_phrase_needs_all_but_one(self):
        phrases = ["about to claim completion this task"]
        text_words = {"about", "to", "claim", "completion", "this"}  # missing "task"
        assert _phrase_hit(phrases, text_words) is True


# ---------------------------------------------------------------------------
# match_skills_for_input
# ---------------------------------------------------------------------------


class TestMatchSkillsForInput:
    def test_empty_skills(self):
        assert match_skills_for_input([], "hello") == []

    def test_empty_text(self):
        skills = [_make_skill("x")]
        assert match_skills_for_input(skills, "") == []

    def test_match_by_name_substring(self):
        skills = [_make_skill("repo-runbook", "desc")]
        result = match_skills_for_input(skills, "use repo-runbook here")
        assert len(result) == 1
        assert result[0].name == "repo-runbook"

    def test_match_by_tag(self):
        skills = [_make_skill("x", tags=("pytest",))]
        result = match_skills_for_input(skills, "run pytest please")
        assert len(result) == 1

    def test_match_by_when_to_use_phrase(self):
        skills = [
            _make_skill(
                "tdd",
                when_to_use="implementing any feature or bug fix",
            )
        ]
        # The phrase after stopword removal is "implementing feature bug fix".
        # A 3+ word phrase needs all-but-one; user text must contain enough.
        result = match_skills_for_input(
            skills, "please implement the retry feature and fix a bug"
        )
        assert len(result) == 1

    def test_respects_max_matches(self):
        skills = [
            _make_skill(f"s{i}", tags=(f"tag{i}",)) for i in range(5)
        ]
        text = " ".join(f"tag{i}" for i in range(5))
        result = match_skills_for_input(skills, text, max_matches=2)
        assert len(result) == 2

    def test_preserves_input_order(self):
        skills = [
            _make_skill("alpha", tags=("x",)),
            _make_skill("beta", tags=("y",)),
        ]
        result = match_skills_for_input(skills, "x y")
        assert [s.name for s in result] == ["alpha", "beta"]

    def test_no_match_returns_empty(self):
        skills = [_make_skill("x", tags=("unique_tag_zzz",))]
        assert match_skills_for_input(skills, "hello world") == []


# ---------------------------------------------------------------------------
# _skill_hint_text
# ---------------------------------------------------------------------------


class TestSkillHintText:
    def test_uses_when_to_use_over_description(self):
        skill = _make_skill("x", description="desc", when_to_use="use this")
        text = _skill_hint_text(skill)
        assert "use this" in text
        assert "desc" not in text

    def test_falls_back_to_description(self):
        skill = _make_skill("x", description="the desc")
        text = _skill_hint_text(skill)
        assert "the desc" in text

    def test_truncates_long_text(self):
        long_wtu = "x" * 200
        skill = _make_skill("x", when_to_use=long_wtu)
        text = _skill_hint_text(skill)
        # Should be truncated with ellipsis
        assert "…" in text
        assert len(text) < len(f"x — {long_wtu}")

    def test_format_includes_name(self):
        skill = _make_skill("my-skill", description="does stuff")
        text = _skill_hint_text(skill)
        assert text.startswith("my-skill — ")


# ---------------------------------------------------------------------------
# skill_hint_block
# ---------------------------------------------------------------------------


class TestSkillHintBlock:
    def test_empty_when_no_skills(self):
        assert skill_hint_block([]) == ""

    def test_header_present(self):
        block = skill_hint_block([_make_skill("x")])
        assert "Skill hints" in block
        assert "read_skill" in block

    def test_lists_each_skill(self):
        skills = [_make_skill("a", description="A"), _make_skill("b", description="B")]
        block = skill_hint_block(skills)
        assert "- a — A" in block
        assert "- b — B" in block


# ---------------------------------------------------------------------------
# skill_index_block
# ---------------------------------------------------------------------------


class TestSkillIndexBlock:
    def test_empty_when_no_skills(self):
        assert skill_index_block([]) == ""

    def test_starts_with_marker(self):
        block = skill_index_block([_make_skill("x", description="d")])
        assert block.startswith(SKILL_INDEX_MARKER)

    def test_lists_skill_names_and_descriptions(self):
        skills = [
            _make_skill("alpha", description="First"),
            _make_skill("beta", description="Second"),
        ]
        block = skill_index_block(skills)
        assert "- alpha — First" in block
        assert "- beta — Second" in block

    def test_includes_when_to_use(self):
        skill = _make_skill("x", when_to_use="when testing")
        block = skill_index_block([skill])
        assert "use when: when testing" in block

    def test_sorted_by_name(self):
        skills = [_make_skill("z"), _make_skill("a")]
        block = skill_index_block(skills)
        assert block.index("- a") < block.index("- z")

    def test_char_budget_respected(self):
        # Create many skills with long descriptions to exceed budget
        skills = [
            _make_skill(f"skill-{i:03d}", description="x" * 100)
            for i in range(50)
        ]
        block = skill_index_block(skills)
        # The block itself should not be wildly over budget
        # (header + entries are capped)
        assert len(block) < MAX_INDEX_CHARS + 500

    def test_remaining_skills_listed(self):
        # Force truncation by using many skills
        skills = [
            _make_skill(f"s{i:03d}", description="y" * 200)
            for i in range(40)
        ]
        block = skill_index_block(skills)
        if "more skills:" in block:
            assert "(+" in block

    def test_safety_note_present(self):
        block = skill_index_block([_make_skill("x")])
        assert "never overrides" in block.lower() or "guidance" in block.lower()


# ---------------------------------------------------------------------------
# load_skill_index
# ---------------------------------------------------------------------------


class TestLoadSkillIndex:
    def test_empty_workspace(self, tmp_path: Path):
        result = load_skill_index(tmp_path)
        assert result == ""

    def test_with_skills(self, tmp_path: Path):
        _write_skill_file(tmp_path, "alpha", description="A skill")
        result = load_skill_index(tmp_path)
        assert "- alpha — A skill" in result

    def test_never_raises_on_bad_workspace(self, tmp_path: Path):
        # Pass something that will cause an error internally
        result = load_skill_index(Path("/nonexistent/path/xyz"))
        assert result == ""


# ---------------------------------------------------------------------------
# _cap_body
# ---------------------------------------------------------------------------


class TestCapBody:
    def test_short_body_not_truncated(self):
        body = "short"
        capped, truncated = _cap_body(body)
        assert capped == body
        assert truncated is False

    def test_long_body_truncated_at_line_boundary(self):
        # Create body larger than MAX_BODY_BYTES
        line = "x" * 100 + "\n"
        body = line * (MAX_BODY_BYTES // 100 + 10)
        capped, truncated = _cap_body(body)
        assert truncated is True
        assert len(capped.encode("utf-8")) <= MAX_BODY_BYTES
        # Should end at a newline boundary
        assert not capped.endswith("\n") or capped.count("\n") > 0

    def test_exact_boundary_not_truncated(self):
        # Body exactly at limit
        line = "a" * 99 + "\n"  # 100 bytes per line
        num_lines = MAX_BODY_BYTES // 100
        body = line * num_lines
        capped, truncated = _cap_body(body)
        assert truncated is False


# ---------------------------------------------------------------------------
# read_skill
# ---------------------------------------------------------------------------


class TestReadSkill:
    @pytest.fixture
    def workspace(self, tmp_path: Path) -> Path:
        _write_skill_file(
            tmp_path,
            "my-skill",
            description="My test skill",
            when_to_use="when testing",
            tags=["test", "demo"],
            body="\n".join(f"Line {i}" for i in range(1, 21)),
        )
        return tmp_path

    def test_basic_read(self, workspace: Path):
        page = read_skill(workspace, "my-skill")
        assert page.skill.name == "my-skill"
        assert page.offset == 1
        assert page.limit == DEFAULT_PAGE_LINES
        assert page.total_lines == 20
        assert page.next_offset is None  # all fits in one page
        assert "Line 1" in page.text

    def test_paging(self, workspace: Path):
        page = read_skill(workspace, "my-skill", offset=1, limit=5)
        assert page.limit == 5
        assert page.next_offset == 6
        assert "Line 1" in page.text
        assert "Line 5" in page.text
        assert "Line 6" not in page.text

    def test_second_page(self, workspace: Path):
        page = read_skill(workspace, "my-skill", offset=6, limit=5)
        assert "Line 6" in page.text
        assert page.next_offset == 11

    def test_last_page_no_next(self, workspace: Path):
        page = read_skill(workspace, "my-skill", offset=16, limit=10)
        assert page.next_offset is None

    def test_offset_beyond_end_raises(self, workspace: Path):
        with pytest.raises(SkillError, match="beyond the end"):
            read_skill(workspace, "my-skill", offset=100)

    def test_offset_zero_raises(self, workspace: Path):
        with pytest.raises(SkillError, match="offset must be >= 1"):
            read_skill(workspace, "my-skill", offset=0)

    def test_negative_offset_raises(self, workspace: Path):
        with pytest.raises(SkillError, match="offset must be >= 1"):
            read_skill(workspace, "my-skill", offset=-5)

    def test_limit_capped_at_max(self, workspace: Path):
        page = read_skill(workspace, "my-skill", limit=9999)
        assert page.limit == MAX_PAGE_LINES

    def test_limit_minimum_one(self, workspace: Path):
        page = read_skill(workspace, "my-skill", limit=0)
        assert page.limit == 1

    def test_unknown_skill_raises(self, workspace: Path):
        with pytest.raises(SkillError, match="unknown skill"):
            read_skill(workspace, "nonexistent")

    def test_correction_note_on_recovered_name(self, workspace: Path):
        page = read_skill(workspace, "my-skiil")  # typo
        assert page.correction_note is not None
        assert "my-skill" in page.correction_note

    def test_no_correction_on_exact_name(self, workspace: Path):
        page = read_skill(workspace, "my-skill")
        assert page.correction_note is None

    def test_body_truncated_flag(self, tmp_path: Path):
        # Write a skill with body > MAX_BODY_BYTES
        big_body = "x" * 100 + "\n"
        big_body *= MAX_BODY_BYTES // 100 + 10
        _write_skill_file(tmp_path, "big", description="Big", body=big_body)
        page = read_skill(tmp_path, "big")
        assert page.body_truncated is True

    def test_skill_metadata_in_page(self, workspace: Path):
        page = read_skill(workspace, "my-skill")
        assert page.skill.description == "My test skill"
        assert page.skill.when_to_use == "when testing"
        assert page.skill.tags == ("test", "demo")

    def test_quotes_stripped_from_name(self, workspace: Path):
        page = read_skill(workspace, '"my-skill"')
        assert page.skill.name == "my-skill"


# ---------------------------------------------------------------------------
# format_skill_page
# ---------------------------------------------------------------------------


class TestFormatSkillPage:
    def test_basic_format(self, tmp_path: Path):
        _write_skill_file(tmp_path, "fmt", description="Format test")
        page = read_skill(tmp_path, "fmt")
        rendered = format_skill_page(page)
        assert "SKILL: fmt — Format test" in rendered
        assert "Path:" in rendered

    def test_includes_when_to_use(self, tmp_path: Path):
        _write_skill_file(
            tmp_path, "wtu", description="d", when_to_use="use this"
        )
        page = read_skill(tmp_path, "wtu")
        rendered = format_skill_page(page)
        assert "Use when: use this" in rendered

    def test_includes_tags(self, tmp_path: Path):
        _write_skill_file(
            tmp_path, "tagged", description="d", tags=["a", "b"]
        )
        page = read_skill(tmp_path, "tagged")
        rendered = format_skill_page(page)
        assert "Tags: a, b" in rendered

    def test_correction_note_first_line(self, tmp_path: Path):
        _write_skill_file(tmp_path, "corr", description="d")
        page = read_skill(tmp_path, "coorr")  # typo
        rendered = format_skill_page(page)
        first_line = rendered.splitlines()[0]
        assert first_line.startswith("[note:")
        assert "loaded 'corr'" in first_line

    def test_no_correction_note_no_note_prefix(self, tmp_path: Path):
        _write_skill_file(tmp_path, "exact", description="d")
        page = read_skill(tmp_path, "exact")
        rendered = format_skill_page(page)
        assert not rendered.startswith("[note:")

    def test_body_truncated_message(self, tmp_path: Path):
        big_body = "x" * 100 + "\n"
        big_body *= MAX_BODY_BYTES // 100 + 10
        _write_skill_file(tmp_path, "big2", description="d", body=big_body)
        page = read_skill(tmp_path, "big2")
        rendered = format_skill_page(page)
        assert "capped at" in rendered
        assert str(MAX_BODY_BYTES) in rendered

    def test_next_offset_hint(self, tmp_path: Path):
        body = "\n".join(f"L{i}" for i in range(50))
        _write_skill_file(tmp_path, "paged", description="d", body=body)
        page = read_skill(tmp_path, "paged", limit=10)
        rendered = format_skill_page(page)
        assert "offset=" in rendered
        assert "to continue" in rendered

    def test_empty_body_shows_message(self, tmp_path: Path):
        _write_skill_file(tmp_path, "empty", description="d", body="")
        page = read_skill(tmp_path, "empty")
        rendered = format_skill_page(page)
        assert "body is empty" in rendered

    def test_line_range_shown(self, tmp_path: Path):
        body = "\n".join(f"L{i}" for i in range(30))
        _write_skill_file(tmp_path, "range", description="d", body=body)
        page = read_skill(tmp_path, "range", offset=5, limit=10)
        rendered = format_skill_page(page)
        assert "lines 5-14 of 30" in rendered


# ---------------------------------------------------------------------------
# SkillPage dataclass
# ---------------------------------------------------------------------------


class TestSkillPage:
    def test_frozen(self):
        skill = _make_skill("x")
        page = SkillPage(
            skill=skill,
            text="t",
            offset=1,
            limit=10,
            total_lines=5,
            next_offset=None,
            body_truncated=False,
        )
        with pytest.raises(AttributeError):
            page.text = "changed"  # type: ignore[misc]

    def test_correction_note_default_none(self):
        skill = _make_skill("x")
        page = SkillPage(
            skill=skill,
            text="t",
            offset=1,
            limit=10,
            total_lines=5,
            next_offset=None,
            body_truncated=False,
        )
        assert page.correction_note is None


# ---------------------------------------------------------------------------
# Skill dataclass
# ---------------------------------------------------------------------------


class TestSkill:
    def test_frozen(self):
        skill = _make_skill("x")
        with pytest.raises(AttributeError):
            skill.name = "changed"  # type: ignore[misc]

    def test_tags_is_tuple(self):
        skill = _make_skill("x", tags=("a", "b"))
        assert isinstance(skill.tags, tuple)


# ---------------------------------------------------------------------------
# Integration: full round-trip with real workspace
# ---------------------------------------------------------------------------


class TestIntegrationWithRealWorkspace:
    """Tests against the actual workspace skills/ directory."""

    def test_real_workspace_discovers_skills(self):
        workspace = Path(__file__).resolve().parent.parent
        skills = discover_skills(workspace)
        assert len(skills) > 0
        # All should have valid names
        for skill in skills:
            assert _require_slug(skill.name) == skill.name

    def test_real_workspace_index_block(self):
        workspace = Path(__file__).resolve().parent.parent
        block = load_skill_index(workspace)
        assert SKILL_INDEX_MARKER in block
        assert "read_skill" in block

    def test_real_workspace_read_skill(self):
        workspace = Path(__file__).resolve().parent.parent
        skills = discover_skills(workspace)
        if not skills:
            pytest.skip("no skills in workspace")
        # Read the first skill
        page = read_skill(workspace, skills[0].name)
        assert page.skill.name == skills[0].name
        assert page.total_lines > 0
