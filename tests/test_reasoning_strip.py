"""Regression tests for repeated-section deduplication (2026-08-19 incident).

The workflow analyze gate printed duplicated ``## 7. CLARIFYING QUESTIONS``
sections. Two compounding causes:

1. The console printer sliced the section-6 marker to ``## 8.``, so the
   slice swallowed section 7 and printed it again in the section-7 pass.
2. The model sometimes emits the same section header and body twice (with
   near-identical rewording, e.g. "inline code comments" vs "inline code
   annotations"). ``strip_reasoning`` kept those duplicates in
   ``project_analysis.md`` — files from 2026-08-15/16/18 contain SEC6/SEC7
   repeated up to 4x.

This file pins ``dedupe_repeated_sections`` / ``extract_section`` and the
analysis-mode dedupe inside ``strip_reasoning``.
"""

import pytest

from agent_core.commands.reasoning_strip import (
    CHECKMARK,
    THINK_CLOSE,
    THINK_OPEN,
    _clean_analysis_sections,
    _is_reasoning_line,
    _strip_taskplan_reasoning,
    dedupe_repeated_sections,
    extract_section,
    strip_reasoning,
)

BLOCKED_RESPONSE = """# Analysis for workspace C:\\Dev\\Agent1

## 1. SCOPE

- audit task

## 6. MISSING INFORMATION (BLOCKERS)

- No definition of "critical" (security vs. performance vs. correctness weighting).
- No statement of what output format is expected (report, annotations, code comments).

## 7. CLARIFYING QUESTIONS

- What weighting \
defines "critical" — security severity, blast radius, performance impact, or a mix?
- What is the required output format — \
a markdown report, inline code comments, or a structured list with rationale per region?

## 8. SUCCESS METRICS & OVERSIGHT

- **Measurable criteria**: concrete verifiable risk.

**BLOCKED:** yes
"""


class TestDedupeRepeatedSections:
    """Repeated section headers keep only their first copy."""

    def test_identical_repeated_section_kept_once(self) -> None:
        r = (
            "## 7. CLARIFYING QUESTIONS\n"
            "- **Q1:** A\n"
            "- **Q2:** B\n"
            "## 7. CLARIFYING QUESTIONS\n"
            "- **Q1:** A\n"
            "- **Q2:** B\n"
        )
        out = dedupe_repeated_sections(r)
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert out.count("**Q1:**") == 1
        assert out.count("**Q2:**") == 1

    def test_near_identical_reworded_section_drained(self) -> None:
        """2026-08-19 case: model rewrote the section with tiny wording diffs."""
        r = (
            "## 7. CLARIFYING QUESTIONS\n"
            "- ... inline code comments ...\n"
            "## 7. CLARIFYING QUESTIONS\n"
            "- ... inline code annotations ...\n"
        )
        out = dedupe_repeated_sections(r)
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "inline code comments" in out
        assert "inline code annotations" not in out

    def test_blockers_suffix_and_plain_header_same_section(self) -> None:
        r = (
            "## 6. MISSING INFORMATION (BLOCKERS)\n"
            "- first copy\n"
            "## 6. MISSING INFORMATION\n"
            "- second copy\n"
        )
        out = dedupe_repeated_sections(r)
        assert out.count("MISSING INFORMATION") == 1
        assert "first copy" in out
        assert "second copy" not in out

    def test_distinct_sections_all_survive(self) -> None:
        out = dedupe_repeated_sections(BLOCKED_RESPONSE)
        for marker in (
            "## 1. SCOPE",
            "## 6. MISSING INFORMATION",
            "## 7. CLARIFYING QUESTIONS",
            "## 8. SUCCESS METRICS",
        ):
            assert out.count(marker) == 1, marker

    def test_triple_duplicate_kept_once(self) -> None:
        r = (
            "## 7. CLARIFYING QUESTIONS\n- copy alpha\n"
            "## 7. CLARIFYING QUESTIONS\n- copy beta\n"
            "## 7. CLARIFYING QUESTIONS\n- copy gamma\n"
        )
        out = dedupe_repeated_sections(r)
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "copy alpha" in out
        assert "copy beta" not in out
        assert "copy gamma" not in out

    def test_no_sections_unchanged(self) -> None:
        text = "no headers here\njust prose\n"
        assert dedupe_repeated_sections(text) == text

    def test_empty_text(self) -> None:
        assert dedupe_repeated_sections("") == ""


class TestExtractSection:
    """A marker extract never swallows the following sections."""

    def test_section6_extract_excludes_section7(self) -> None:
        deduped = dedupe_repeated_sections(BLOCKED_RESPONSE)
        sec6 = extract_section(deduped, "## 6. MISSING INFORMATION")
        assert sec6.startswith("## 6. MISSING INFORMATION (BLOCKERS)")
        assert "CLARIFYING QUESTIONS" not in sec6

    def test_section7_extract_excludes_section8(self) -> None:
        deduped = dedupe_repeated_sections(BLOCKED_RESPONSE)
        sec7 = extract_section(deduped, "## 7. CLARIFYING QUESTIONS")
        assert sec7.startswith("## 7. CLARIFYING QUESTIONS")
        assert "SUCCESS METRICS" not in sec7
        assert "BLOCKED" not in sec7

    def test_missing_marker_returns_empty(self) -> None:
        assert extract_section("## 1. SCOPE\n- x\n", "## 6. MISSING INFORMATION") == ""

    def test_console_pipeline_prints_each_section_once(self, capsys) -> None:
        """Full blocked-gate print path: 6 once, 7 once, even when the model
        emitted the 7-section twice (2026-08-19 10:15:40 run)."""
        r = BLOCKED_RESPONSE.replace(
            "## 8. SUCCESS METRICS",
            "## 7. CLARIFYING QUESTIONS\n"
            '- What weighting defines "critical" — security '
            "severity, blast radius, performance impact, or a mix?\n"
            "- What is the required output format — a markdown report, inline "
            "code annotations, or a structured list with rationale per region?\n"
            "\n"
            "## 8. SUCCESS METRICS",
        )
        deduped = dedupe_repeated_sections(r)
        printed = []
        for marker in ("## 6. MISSING INFORMATION", "## 7. CLARIFYING QUESTIONS"):
            section_text = extract_section(deduped, marker)
            if not section_text:
                continue
            print(section_text)
            print("")
            printed.append(section_text)
        out = capsys.readouterr().out
        assert out.count("## 6. MISSING INFORMATION (BLOCKERS)") == 1
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "inline code comments" in out
        assert "inline code annotations" not in out
        assert len(printed) == 2


class TestStripReasoningAnalysisDedupe:
    """project_analysis.md no longer keeps model-emitted duplicates."""

    def test_line_by_line_path_dedupes(self) -> None:
        """Blocked runs (no Refinement/Verification) use the line-by-line
        branch; repeated sections must still collapse."""
        out = strip_reasoning(BLOCKED_RESPONSE, mode="analysis")
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1

    def test_model_emitted_duplicate_removed_from_file_content(self) -> None:
        r = BLOCKED_RESPONSE.replace(
            "**BLOCKED:** yes",
            "## 7. CLARIFYING QUESTIONS\n"
            '- What weighting defines "critical" — security '
            "severity, blast radius, performance impact, or a mix?\n"
            "- What is the required output format — a markdown report, inline "
            "code annotations, or a structured list with rationale per region?\n"
            "\n"
            "**BLOCKED:** yes",
        )
        out = strip_reasoning(r, mode="analysis")
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "inline code comments" in out
        assert "inline code annotations" not in out
        assert "**BLOCKED:** yes" in out

    def test_trailing_duplicate_does_not_swallow_blocked_marker(self) -> None:
        """A repeated section at the end must not drain the BLOCKED line."""
        r = (
            "## 7. CLARIFYING QUESTIONS\n"
            "- first copy\n"
            "## 7. CLARIFYING QUESTIONS\n"
            "- second copy\n"
            "**BLOCKED:** yes\n"
        )
        out = dedupe_repeated_sections(r)
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "first copy" in out
        assert "second copy" not in out
        assert "**BLOCKED:** yes" in out

    def test_clean_sections_path_dedupes(self) -> None:
        """Refinement-bearing responses go through _clean_analysis_sections."""
        r = BLOCKED_RESPONSE.replace("**BLOCKED:** yes", "**BLOCKED:** no") + (
            "\n## Refinement (self-critique)\n- gap one\n"
        )
        out = strip_reasoning(r, mode="analysis")
        assert out.count("## 7. CLARIFYING QUESTIONS") == 1
        assert "## Refinement" in out

    def test_light_mode_untouched(self) -> None:
        """plan/entities/taskplan stripping must not run section dedupe."""
        r = "## 7. CLARIFYING QUESTIONS\n- A\n## 7. CLARIFYING QUESTIONS\n- B\n"
        out = strip_reasoning(r, mode="light")
        assert out.count("## 7. CLARIFYING QUESTIONS") == 2


#: Leaked chain-of-thought lines, one per detection branch in
#: ``_is_reasoning_line``.  Each entry is written the way the model actually
#: emitted it in a ``project_analysis.md`` file.
_REASONING_LEAKS = [
    "I need to check the file list first",  # prefix list
    f"Done {CHECKMARK}",  # checkmark line
    "Result: Output matches response",  # embedded verdict phrase
    "Step 3 -> *Proceeds*",  # arrow verdict
    "So it Proceeds.",  # short trailing "Proceeds."
    "Module exists? Yes.",  # short Q/A verdict
    "Checked.",  # bare acknowledgement
    "1. `agent.py` — description",  # numbered file bullet
    "## Analysis to critique:",  # critique marker
    "And then the gate rejects it",  # continuation sentence
    "```python",  # opening code fence as reasoning
    "...",  # bare ellipsis
    "2. Sandbox check before write",  # numbered plan step
    "4. Context window is large",  # numbered plan step
    "3. Shell command output",  # numbered plan step
    "- the provided analysis is shallow",  # bulleted critique preamble
    '- "No explicit definition" quoted back',  # bulleted quote preamble
    "-> True, but misses the case",  # arrow contrast
    "also, the file may not exist",  # continuation sentence
    "this is the same helper as before",  # self-reference
    "- **)Verdict**)",  # malformed verdict label
    "- **Verdict**",  # bare bold label, no content
    "- **Missed points**: the retry path",  # bold label with content
    "- Missing metrics: coverage number",  # missing-metrics bullet
    "does enforce boundary checks already",  # self-argument fragment
    "if path: return None",  # embedded code snippet
    "`agent.py` should be used",  # backtick-led line
    "the file, wait, no. it does not",  # mid-line self-correction
    "Then let me re-read it once more",  # mid-line "let me re-read"
    "and then immediately the gate fails",  # continuation sentence
    "looks like a draft of the report",  # draft phrase
    "the prompt says",  # exact prompt echo
    "the prompt says to keep it short",  # prompt echo with tail
    "The provided analysis says nothing",  # provided-analysis echo
    "Check tone: formal",  # tone checklist
    "Format: markdown table",  # format checklist
    "def safe_path(p):",  # function definition draft
    "from agent_core import safety",  # short import draft
    "so `agent.py` uses the secure one",  # conclusion sentence
    "So `agent.py` actually uses the secure one.",  # exact self-verification line
    "however, `agent.py` do not validate",  # contrast sentence
    "path = path[2:]",  # normalisation snippet
    "path = path[1:]",  # normalisation snippet, other slice
    "timeout_match = re.search(p, cmd)",  # timeout snippet
    "all set. producing the report now",  # short acknowledgement
]


class TestIsReasoningLineDetectors:
    """Every leaked-reasoning branch flags its line."""

    @pytest.mark.parametrize("line", _REASONING_LEAKS)
    def test_leak_is_flagged(self, line: str) -> None:
        assert _is_reasoning_line(line.strip()) is True, line

    @pytest.mark.parametrize(
        "line",
        [
            "## 1. SCOPE",
            "- audit task",
            "**BLOCKED:** yes",
            "## 6. MISSING INFORMATION (BLOCKERS)",
            "The module reads the config from disk.",
            "- What weighting defines critical severity?",
            "def _is_reasoning_line(stripped: str) -> bool:",
            "## 8. SUCCESS METRICS",
        ],
    )
    def test_real_content_is_kept(self, line: str) -> None:
        assert _is_reasoning_line(line.strip()) is False, line

    def test_leading_number_and_bold_are_stripped_before_matching(self) -> None:
        """``3. **Wait, I should verify**`` is still recognised."""
        assert _is_reasoning_line("3. **Wait, I should verify**") is True


class TestStripReasoningTagHandling:
    """Tag/marker stripping and the fully-wrapped fallback."""

    def test_empty_text_is_returned_as_is(self) -> None:
        assert strip_reasoning("") == ""

    def test_response_fully_wrapped_in_think_tags_keeps_content(self) -> None:
        """A whole answer inside think tags is kept, only the tags go."""
        out = strip_reasoning(f"{THINK_OPEN}## 1. SCOPE\n- keep me{THINK_CLOSE}")
        assert "keep me" in out
        assert "think" not in out

    def test_light_mode_drops_taskplan_reasoning_paragraph(self) -> None:
        r = (
            "Let's plan the task.\n"
            "\n"
            "1. `agent.py` — wire the gate\n"
        )
        out = strip_reasoning(r, mode="light")
        assert "Let's plan" not in out
        assert "1. `agent.py` — wire the gate" in out


class TestStripTaskplanReasoning:
    """Analysis-mode helpers: taskplan blocks and section cleanup."""

    def test_reasoning_line_and_fragment_are_dropped(self) -> None:
        r = (
            "- CRITICAL: do not touch the schema\n"
            "or XML tags would break\n"
            "1. `agent.py` — real task\n"
        )
        out = _strip_taskplan_reasoning(r)
        assert "CRITICAL" not in out
        assert "or XML tags" not in out
        assert "1. `agent.py` — real task" in out

    def test_blank_line_ends_a_reasoning_block(self) -> None:
        r = "Let's start\n\nContent after the block\n"
        out = _strip_taskplan_reasoning(r)
        assert "Let's start" not in out
        assert "Content after the block" in out

    def test_task_item_ends_a_reasoning_block(self) -> None:
        r = "Let's start\n1. `agent.py` — task\n"
        out = _strip_taskplan_reasoning(r)
        assert "Let's start" not in out
        assert "1. `agent.py` — task" in out


class TestCleanAnalysisSections:
    """``_clean_analysis_sections`` header/section extraction."""

    def test_leading_blank_lines_and_header_before_section_one(self) -> None:
        r = "\n\n# Analysis for workspace\n| meta | value |\n## 1. SCOPE\n- audit\n"
        out = _clean_analysis_sections(r)
        assert "# Analysis for workspace" in out
        assert "## 1. SCOPE" in out

    def test_no_column_zero_section_header_returns_text_unchanged(self) -> None:
        """An indented ``## 1.`` is not a section header, so nothing is cut."""
        r = " # indented\n ## 1. SCOPE\n- audit\n"
        assert _clean_analysis_sections(r) == r

    def test_verification_section_without_refinement_is_appended(self) -> None:
        r = "## 1. SCOPE\n- audit\n## Verification\n- checked\n"
        out = _clean_analysis_sections(r)
        assert "## 1. SCOPE" in out
        assert "## Verification" in out
        assert "- checked" in out

    def test_refinement_section_is_cleaned_and_verification_follows(self) -> None:
        r = (
            "## 1. SCOPE\n- audit\n"
            "## Refinement (self-critique)\n"
            "I need to tighten this\n"
            "- gap one\n"
            "## Verification\n- checked\n"
        )
        out = _clean_analysis_sections(r)
        assert "I need to tighten this" not in out
        assert "- gap one" in out
        assert "## Verification" in out


class TestExtractSectionTail:
    """``extract_section`` when the marker is the last section."""

    def test_last_section_runs_to_end_of_text(self) -> None:
        text = "## 1. SCOPE\n- audit\n## 8. SUCCESS METRICS\n- criteria\n"
        section = extract_section(text, "## 8. SUCCESS METRICS")
        assert section == "## 8. SUCCESS METRICS\n- criteria"
