"""Characterization tests for agent_core.llm.parallel (pure-logic parts)."""
from __future__ import annotations


from agent_core.llm.parallel import (
    ParallelResult,
    ParallelRun,
    parse_verdict,
    summarize,
    _looks_negative,
    _error_or_exception,
    VERDICT_INSTRUCTION,
)


class TestParseVerdict:
    """Characterization tests for parse_verdict."""

    def test_empty_text(self):
        verdict, reason = parse_verdict("")
        assert verdict is None
        assert reason == ""

    def test_no_verdict_line(self):
        verdict, reason = parse_verdict("This is just normal text.")
        assert verdict is None
        assert reason == ""

    def test_approve_verdict(self):
        text = "Some analysis here.\nVERDICT: APPROVE\nREASON: Looks good."
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert reason == "Looks good."

    def test_reject_verdict(self):
        text = "Analysis shows issues.\nVERDICT: REJECT\nREASON: Has bugs."
        verdict, reason = parse_verdict(text)
        assert verdict is False
        assert reason == "Has bugs."

    def test_accept_is_approve(self):
        text = "VERDICT: ACCEPT\nREASON: Fine."
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert reason == "Fine."

    def test_deny_is_reject(self):
        text = "VERDICT: DENY\nREASON: Not acceptable."
        verdict, reason = parse_verdict(text)
        assert verdict is False
        assert reason == "Not acceptable."

    def test_no_keyword_is_reject(self):
        text = "VERDICT: NO\nREASON: Wrong."
        verdict, reason = parse_verdict(text)
        assert verdict is False
        assert reason == "Wrong."

    def test_last_verdict_wins(self):
        text = (
            "Initial thought:\nVERDICT: APPROVE\n"
            "But then I reconsidered:\nVERDICT: REJECT\nREASON: Found a bug."
        )
        verdict, reason = parse_verdict(text)
        assert verdict is False
        assert reason == "Found a bug."

    def test_case_insensitive(self):
        text = "verdict: approve\nreason: ok"
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert reason == "ok"

    def test_markdown_bold_verdict(self):
        text = "**VERDICT:** APPROVE\n**REASON:** Solid code."
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert reason == "Solid code."

    def test_bullet_prefix_verdict(self):
        text = "- VERDICT: REJECT\n- REASON: Fails tests"
        verdict, reason = parse_verdict(text)
        assert verdict is False
        assert reason == "Fails tests"

    def test_no_reason_line(self):
        text = "VERDICT: APPROVE"
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert reason == ""

    def test_reason_truncated_to_300(self):
        long_reason = "x" * 500
        text = f"VERDICT: APPROVE\nREASON: {long_reason}"
        verdict, reason = parse_verdict(text)
        assert verdict is True
        assert len(reason) <= 300


class TestLooksNegative:
    """Characterization tests for _looks_negative."""

    def test_empty_is_negative(self):
        assert _looks_negative("") is True

    def test_whitespace_only_is_negative(self):
        assert _looks_negative("   ") is True

    def test_starts_with_no(self):
        assert _looks_negative("No, this won't work.") is True

    def test_starts_with_nope(self):
        assert _looks_negative("Nope, that's wrong.") is True

    def test_starts_with_not_ok(self):
        assert _looks_negative("Not ok at all.") is True

    def test_starts_with_invalid(self):
        assert _looks_negative("Invalid input detected.") is True

    def test_starts_with_bug(self):
        assert _looks_negative("Bug found in line 42.") is True

    def test_starts_with_fails(self):
        assert _looks_negative("Fails the test suite.") is True

    def test_starts_with_reject(self):
        assert _looks_negative("Reject this proposal.") is True

    def test_positive_text_not_negative(self):
        assert _looks_negative("This looks great, approve it.") is False

    def test_case_insensitive(self):
        assert _looks_negative("NOPE") is True


class TestErrorOrException:
    """Characterization tests for _error_or_exception."""

    def test_normal_string_result(self):
        text, exc = _error_or_exception("Hello world")
        assert text == "Hello world"
        assert exc == ""

    def test_none_result(self):
        text, exc = _error_or_exception(None)
        assert text == ""
        assert exc == ""

    def test_empty_string_result(self):
        text, exc = _error_or_exception("")
        assert text == ""
        assert exc == ""

    def test_exception_result(self):
        err = RuntimeError("connection failed")
        text, exc = _error_or_exception(err)
        assert text == ""
        assert "RuntimeError" in exc
        assert "connection failed" in exc

    def test_base_exception_result(self):
        err = KeyboardInterrupt()
        text, exc = _error_or_exception(err)
        assert text == ""
        assert "KeyboardInterrupt" in exc


class TestParallelResult:
    """Characterization tests for ParallelResult dataclass."""

    def test_ok_result_error_property(self):
        r = ParallelResult(
            model="test", provider="lmstudio", text="good", ok=True
        )
        assert r.error == ""

    def test_failed_result_uses_exception(self):
        r = ParallelResult(
            model="test", provider="lmstudio", text="", ok=False,
            exception="TimeoutError: timed out"
        )
        assert r.error == "TimeoutError: timed out"

    def test_failed_result_uses_text_when_no_exception(self):
        r = ParallelResult(
            model="test", provider="lmstudio",
            text="[Error: Connection refused]", ok=False
        )
        assert "[Error:" in r.error

    def test_verdict_label_approve(self):
        r = ParallelResult(
            model="m", provider="p", text="", ok=True, verdict=True
        )
        assert r.verdict_label == "APPROVE"

    def test_verdict_label_reject(self):
        r = ParallelResult(
            model="m", provider="p", text="", ok=True, verdict=False
        )
        assert r.verdict_label == "REJECT"

    def test_verdict_label_none(self):
        r = ParallelResult(
            model="m", provider="p", text="", ok=True, verdict=None
        )
        assert r.verdict_label == ""


class TestParallelRun:
    """Characterization tests for ParallelRun."""

    def _make_run(self, results=None):
        run = ParallelRun(template_id="test-template")
        if results:
            run.results = results
        return run

    def test_ok_results_filters(self):
        r1 = ParallelResult(model="a", provider="p", text="ok", ok=True)
        r2 = ParallelResult(model="b", provider="p", text="", ok=False)
        run = self._make_run([r1, r2])
        assert len(run.ok_results) == 1
        assert run.ok_results[0].model == "a"

    def test_failed_results_filters(self):
        r1 = ParallelResult(model="a", provider="p", text="ok", ok=True)
        r2 = ParallelResult(model="b", provider="p", text="", ok=False)
        run = self._make_run([r1, r2])
        assert len(run.failed_results) == 1
        assert run.failed_results[0].model == "b"

    def test_agree_records_votes(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: APPROVE\nREASON: Good", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)
        assert r1.verdict is True
        votes = run.voter.vote_status("test-template")
        assert votes["total"] == 1
        assert votes["yes"] == 1

    def test_agree_with_mismatch(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: REJECT\nREASON: Bad", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)  # reference is APPROVE, model says REJECT
        assert r1.verdict is False
        votes = run.voter.vote_status("test-template")
        assert votes["yes"] == 0  # mismatch -> not counted as yes

    def test_auto_agree_counts_structured(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: APPROVE\nREASON: ok", ok=True
        )
        r2 = ParallelResult(model="b", provider="p", text="no verdict here", ok=True)
        run = self._make_run([r1, r2])
        recorded = run.auto_agree()
        assert recorded == 1  # only r1 has a parseable verdict
        assert r1.verdict is True
        assert r2.verdict is None

    def test_votes_structured_property(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: APPROVE\nREASON: ok", ok=True, verdict=True
        )
        r2 = ParallelResult(model="b", provider="p", text="", ok=True, verdict=None)
        run = self._make_run([r1, r2])
        assert run.votes_structured == 1

    def test_quorum_reached_no_votes(self):
        run = self._make_run()
        assert run.quorum_reached() is False

    def test_quorum_reached_with_yes(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: APPROVE\nREASON: ok", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)
        assert run.quorum_reached(quorum_threshold=0.5) is True

    def test_quorum_not_reached(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: REJECT\nREASON: bad", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)  # reference APPROVE, model says REJECT -> no
        assert run.quorum_reached(quorum_threshold=0.5) is False

    def test_consensus_no_votes(self):
        run = self._make_run()
        assert "no usable" in run.consensus()

    def test_consensus_approve(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: APPROVE\nREASON: ok", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)
        result = run.consensus()
        assert "APPROVE" in result

    def test_consensus_no_agreement(self):
        r1 = ParallelResult(
            model="a", provider="p",
            text="VERDICT: REJECT\nREASON: bad", ok=True
        )
        run = self._make_run([r1])
        run.agree(verdict=True)
        result = run.consensus()
        assert "no consensus" in result


class TestSummarize:
    """Characterization tests for summarize."""

    def test_empty_run(self):
        run = ParallelRun(template_id="empty")
        text = summarize(run)
        assert "0 model(s)" in text

    def test_ok_result_in_summary(self):
        r = ParallelResult(
            model="gpt-4", provider="openai", text="good", ok=True,
            device="cloud"
        )
        run = ParallelRun(template_id="test")
        run.results = [r]
        text = summarize(run)
        assert "gpt-4" in text
        assert "[ok]" in text

    def test_failed_result_in_summary(self):
        r = ParallelResult(
            model="bad-model", provider="lmstudio",
            text="[Error: timeout]", ok=False
        )
        run = ParallelRun(template_id="test")
        run.results = [r]
        text = summarize(run)
        assert "ERROR" in text
        assert "bad-model" in text

    def test_verdict_in_summary(self):
        r = ParallelResult(
            model="m", provider="p", text="", ok=True,
            verdict=True, verdict_reason="All good"
        )
        run = ParallelRun(template_id="test")
        run.results = [r]
        text = summarize(run)
        assert "[APPROVE]" in text


class TestVerdictInstruction:
    """Verify the VERDICT_INSTRUCTION constant is well-formed."""

    def test_contains_verdict_keyword(self):
        assert "VERDICT:" in VERDICT_INSTRUCTION

    def test_contains_approve_and_reject(self):
        assert "APPROVE" in VERDICT_INSTRUCTION
        assert "REJECT" in VERDICT_INSTRUCTION

    def test_contains_reason_format(self):
        assert "REASON:" in VERDICT_INSTRUCTION
