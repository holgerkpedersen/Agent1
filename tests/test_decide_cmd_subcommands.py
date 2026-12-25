"""Coverage for the ``decide`` subcommands on the REPL surface.

``agent_core/commands/decide_cmd.py`` was at 37% coverage: only the
``improve``/``apply``/``autonomous``/``discrepancies`` paths had tests.  These
tests drive the REAL :class:`DecideCommand` against a real temp workspace (no
mocks, no LLM, no network) and pin the printing/validation contract of the
remaining subcommands:

- ``decide`` with no args prints usage and stays out of the ledger.
- ``add`` / ``list`` / ``show`` / ``set-status`` / ``categories`` / ``link``.
- ``review`` in lenient and ``--strict`` mode over stale / contradiction /
  meta_warning ledgers.
- ``extract`` selection parsing, range parsing and the unverified-claim gate.
- ``check`` and ``resolve`` short-circuits (no decisions, missing ids).
"""

from __future__ import annotations

import asyncio

import pytest

from agent_core.commands import base as cmd_base
from agent_core.commands.decide_cmd import DecideCommand
from agent_core.commands.base import clear_stop
from agent_core.decisions import (
    STATUS_ACTIVE,
    STATUS_SUPERSEDED,
    add_decision,
    load_decisions,
    record_autonomous_decisions,
    record_discrepancy,
    save_decisions,
)


@pytest.fixture(autouse=True)
def _clean_flow_state():
    """No test may leak a flow-stop into another one."""
    clear_stop()
    yield
    clear_stop()


class _Agent:
    """Minimal stand-in for Agent: the command only needs ``workspace``."""

    def __init__(self, workspace):
        self.workspace = str(workspace)


def _run(argv, agent) -> bool:
    """Execute *argv* through the real dispatch path."""
    return asyncio.run(DecideCommand().execute(list(argv), agent))


def _file(ws, name):
    path = ws / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x = 1\n", encoding="utf-8")
    return name


# ── dispatch / add / list ────────────────────────────────────────────────


def test_no_args_prints_usage_and_writes_nothing(tmp_path, capsys):
    assert _run([], _Agent(tmp_path)) is True

    out = capsys.readouterr().out
    assert "Usage: decide" in out
    assert "decide list" in out
    assert load_decisions(tmp_path) == []


def test_add_requires_a_title(tmp_path, capsys):
    # ``decide ""`` — an explicit empty title reaches _cmd_add with title == "".
    assert _run([""], _Agent(tmp_path)) is True

    assert "Title required" in capsys.readouterr().out
    assert load_decisions(tmp_path) == []


def test_add_records_flags_title_first(tmp_path, capsys):
    _file(tmp_path, "a.py")
    _file(tmp_path, "b.py")
    _run(
        [
            "Prefer SQLite",
            "--why",
            "file db",
            "--what",
            "use sqlite",
            "--tags",
            "db, storage",
            "--files",
            "a.py,b.py",
            "--category",
            "architecture",
        ],
        _Agent(tmp_path),
    )

    out = capsys.readouterr().out
    assert "Recorded decision #" in out
    [record] = load_decisions(tmp_path)
    assert record["title"] == "Prefer SQLite"
    assert record["context"] == "file db"
    assert record["decision"] == "use sqlite"
    assert record["tags"] == ["db", "storage"]
    assert record["affected_files"] == ["a.py", "b.py"]
    assert record["category"] == "architecture"


def test_list_reports_when_empty(tmp_path, capsys):
    assert _run(["list"], _Agent(tmp_path)) is True
    assert "No decisions found." in capsys.readouterr().out


def test_list_summary_and_row_annotations(tmp_path, capsys):
    ws = tmp_path
    first = add_decision(
        ws,
        title="Active one",
        decision="d",
        affected_files=[_file(ws, "a.py")],
        tags=["core"],
        category="arch",
    )
    second = add_decision(
        ws,
        title="Superseded one",
        decision="d2",
        tags=["legacy"],
    )
    decisions = load_decisions(ws)
    for record in decisions:
        if record["id"] == second["id"]:
            record["status"] = STATUS_SUPERSEDED
    save_decisions(ws, decisions)

    assert _run(["list", "--summary"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Total: 2 decisions" in out
    assert "by status:" in out
    assert "by category:" in out
    assert f"#{first['id']}" in out and "Active one" in out
    assert f"[{STATUS_SUPERSEDED}]" in out
    assert "{arch}" in out


def test_list_open_filters_to_decisions_with_open_contradictions(tmp_path, capsys):
    ws = tmp_path
    clean_id = add_decision(ws, title="Clean", decision="d")["id"]
    noisy_id = add_decision(ws, title="Noisy", decision="d")["id"]
    decisions = load_decisions(ws)
    for record in decisions:
        if record["id"] == noisy_id:
            record["contradictions"] = [{"id": "x", "status": "open"}]
    save_decisions(ws, decisions)

    assert _run(["list", "--open"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert noisy_id in out
    assert clean_id not in out
    assert "1 decision(s):" in out


def test_list_filters_by_tag(tmp_path, capsys):
    ws = tmp_path
    add_decision(ws, title="Tagged", decision="d", tags=["perf"])
    add_decision(ws, title="Other", decision="d", tags=["ux"])

    assert _run(["list", "--tag", "perf"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Tagged" in out
    assert "Other" not in out


# ── show ─────────────────────────────────────────────────────────────────


def test_show_without_id_prints_usage(tmp_path, capsys):
    assert _run(["show"], _Agent(tmp_path)) is True
    assert "Usage: decide show" in capsys.readouterr().out


def test_show_prints_every_populated_field(tmp_path, capsys):
    ws = tmp_path
    record = add_decision(
        ws,
        title="Show me",
        context="ctx",
        decision="dec",
        rationale="because",
        affected_files=[_file(ws, "a.py")],
        tags=["t1", "t2"],
    )

    assert _run(["show", record["id"]], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "title: Show me" in out
    assert "context: ctx" in out
    assert "decision: dec" in out
    assert "rationale: because" in out
    assert "tags: t1, t2" in out
    assert "affected_files: a.py" in out


def test_show_reports_a_missing_id(tmp_path, capsys):
    add_decision(tmp_path, title="Present", decision="d")
    assert _run(["show", "nope"], _Agent(tmp_path)) is True
    assert "not found" in capsys.readouterr().out


# ── set-status / categories ──────────────────────────────────────────────


def test_set_status_validates_arity_and_status(tmp_path, capsys):
    assert _run(["set-status"], _Agent(tmp_path)) is True
    assert "Usage: decide set-status" in capsys.readouterr().out

    assert _run(["set-status", "001", "bogus"], _Agent(tmp_path)) is True
    out = capsys.readouterr().out
    assert "Invalid status 'bogus'" in out
    assert "active" in out


def test_set_status_updates_and_reports_the_transition(tmp_path, capsys):
    ws = tmp_path
    decision_id = add_decision(ws, title="Flip me", decision="d")["id"]

    assert _run(["set-status", decision_id, STATUS_SUPERSEDED], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert f"{STATUS_ACTIVE} -> {STATUS_SUPERSEDED}" in out
    stored = next(d for d in load_decisions(ws) if d["id"] == decision_id)
    assert stored["status"] == STATUS_SUPERSEDED


def test_set_status_reports_a_missing_id(tmp_path, capsys):
    add_decision(tmp_path, title="Present", decision="d")
    assert _run(["set-status", "nope", STATUS_ACTIVE], _Agent(tmp_path)) is True
    assert "not found" in capsys.readouterr().out


def test_categories_with_an_empty_ledger(tmp_path, capsys):
    assert _run(["categories"], _Agent(tmp_path)) is True
    assert "No decisions recorded." in capsys.readouterr().out


def test_categories_prints_counts(tmp_path, capsys):
    ws = tmp_path
    add_decision(ws, title="A", decision="d", category="arch")
    add_decision(ws, title="B", decision="d", category="arch")
    add_decision(ws, title="C", decision="d", category="perf")

    assert _run(["categories"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "3 decision(s) across 2 categories" in out
    assert "arch" in out and "2" in out
    assert "perf" in out


# ── link ─────────────────────────────────────────────────────────────────


def test_link_requires_two_ids(tmp_path, capsys):
    assert _run(["link", "a"], _Agent(tmp_path)) is True
    assert "Usage: decide link" in capsys.readouterr().out


def test_link_records_the_contradiction_both_ways(tmp_path, capsys):
    ws = tmp_path
    id1 = add_decision(ws, title="One", decision="d")["id"]
    id2 = add_decision(ws, title="Two", decision="d")["id"]

    assert _run(["link", id1, id2, "--why", "same file"], _Agent(ws)) is True

    assert f"Linked #{id1} -> #{id2}: same file" in capsys.readouterr().out
    stored = {d["id"]: d for d in load_decisions(ws)}
    assert stored[id1]["contradictions"][0]["id"] == id2
    assert stored[id1]["contradictions"][0]["status"] == "linked"
    assert stored[id1]["contradictions"][0]["reason"] == "same file"
    assert stored[id2]["contradictions"][0]["id"] == id1


def test_link_without_reason_says_so(tmp_path, capsys):
    ws = tmp_path
    id1 = add_decision(ws, title="One", decision="d")["id"]
    id2 = add_decision(ws, title="Two", decision="d")["id"]

    assert _run(["link", id1, id2], _Agent(ws)) is True

    assert "no reason given" in capsys.readouterr().out


def test_link_reports_the_missing_id(tmp_path, capsys):
    ws = tmp_path
    known = add_decision(ws, title="One", decision="d")["id"]

    assert _run(["link", known, "ghost"], _Agent(ws)) is True

    assert "Decision #ghost not found" in capsys.readouterr().out


# ── review ───────────────────────────────────────────────────────────────


def test_review_with_an_empty_ledger(tmp_path, capsys):
    assert _run(["review"], _Agent(tmp_path)) is True
    assert "No decisions recorded." in capsys.readouterr().out


def test_review_clean_ledger_reports_all_clear(tmp_path, capsys):
    ws = tmp_path
    add_decision(ws, title="Healthy", decision="d", affected_files=[_file(ws, "a.py")])

    assert _run(["review"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "All recorded affected_files exist on disk." in out
    assert "No open contradictions." in out
    assert "No meta_warnings." in out
    assert "Tip: `decide show" in out


def test_review_strict_clean_ledger_passes(tmp_path, capsys):
    ws = tmp_path
    add_decision(ws, title="Healthy", decision="d", affected_files=[_file(ws, "a.py")])

    assert _run(["review", "--strict"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "OK (strict mode, all checks passed)." in out


def test_review_lists_stale_contradiction_and_meta_warning(tmp_path, capsys):
    ws = tmp_path
    doomed = _file(ws, "agent_core/missing.py")
    add_decision(
        ws,
        title="Stale ref",
        decision="d",
        affected_files=[doomed],
    )
    (ws / doomed).unlink()
    noisy_id = add_decision(ws, title="Open contradiction", decision="d")["id"]
    warned_id = add_decision(ws, title="Warned", decision="d")["id"]
    decisions = load_decisions(ws)
    for record in decisions:
        if record["id"] == noisy_id:
            record["contradictions"] = [{"id": "007", "status": "open"}]
        if record["id"] == warned_id:
            record["meta_warnings"] = ["unverified claim"]
    save_decisions(ws, decisions)

    assert _run(["review"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "reference missing files" in out
    assert "agent_core/missing.py" in out
    assert "with open contradictions" in out
    assert "open vs 007" in out
    assert "carry meta_warnings" in out
    assert "unverified claim" in out


def test_review_strict_fails_on_stale_files(tmp_path, capsys):
    ws = tmp_path
    doomed = _file(ws, "agent_core/missing.py")
    add_decision(
        ws,
        title="Stale ref",
        decision="d",
        affected_files=[doomed],
    )
    (ws / doomed).unlink()

    assert _run(["review", "--strict"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "FAIL:" in out
    assert "OK (strict mode" not in out


# ── check / resolve short-circuits ───────────────────────────────────────


def test_check_without_text_and_empty_stdin_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cmd_base, "read_input", lambda *a, **k: "")
    import agent_core.commands.decide_cmd as decide_module

    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "")

    assert _run(["check"], _Agent(tmp_path)) is True

    assert "No decision text provided." in capsys.readouterr().out


def test_check_on_an_empty_ledger_short_circuits(tmp_path, capsys):
    assert _run(["check", "--text", "new idea"], _Agent(tmp_path)) is True
    assert "No existing decisions." in capsys.readouterr().out


def test_resolve_requires_two_ids(tmp_path, capsys):
    assert _run(["resolve", "a"], _Agent(tmp_path)) is True
    assert "Usage: decide resolve" in capsys.readouterr().out


def test_resolve_reports_the_missing_id(tmp_path, capsys):
    ws = tmp_path
    known = add_decision(ws, title="One", decision="d")["id"]

    assert _run(["resolve", known, "ghost"], _Agent(ws)) is True

    assert "Decision #ghost not found" in capsys.readouterr().out


# ── extract ──────────────────────────────────────────────────────────────


def test_extract_reports_an_unreadable_source(tmp_path, capsys):
    assert _run(["extract", "--from", "nope.md"], _Agent(tmp_path)) is True
    assert "Cannot read" in capsys.readouterr().out


def test_extract_with_no_candidates_writes_nothing(tmp_path, capsys, monkeypatch):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\nNothing here.\n", encoding="utf-8")
    import agent_core.commands.decide_cmd as decide_module

    async def _none(*a, **k):
        return []

    monkeypatch.setattr(decide_module, "extract_from_analysis", _none)

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    assert "No decision candidates found." in capsys.readouterr().out
    assert load_decisions(ws) == []


def test_extract_declining_records_nothing(tmp_path, capsys, monkeypatch):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [
            {
                "title": "Candidate one",
                "context": "ctx",
                "decision": "dec",
                "tags": ["t"],
                "affected_files": [],
            }
        ]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "n")

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Candidate one" in out
    assert "No decisions recorded." in out
    assert load_decisions(ws) == []


def test_extract_records_every_candidate_on_all(tmp_path, capsys, monkeypatch):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [
            {
                "title": "Candidate one",
                "context": "ctx",
                "decision": "dec one",
                "tags": ["t"],
                "affected_files": [],
            },
            {
                "title": "Candidate two",
                "context": "ctx2",
                "decision": "dec two",
                "tags": [],
                "affected_files": [],
            },
        ]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "all")
    monkeypatch.setattr("builtins.input", lambda *a, **k: "because")

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    titles = [d["title"] for d in load_decisions(ws)]
    assert titles == ["Candidate one", "Candidate two"]
    assert "Recorded #" in capsys.readouterr().out


def test_extract_range_selection_records_only_the_slice(
    tmp_path, capsys, monkeypatch
):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [
            {
                "title": f"Candidate {i}",
                "decision": "dec",
                "tags": [],
                "affected_files": [],
            }
            for i in range(1, 4)
        ]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "1-2")
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    assert [d["title"] for d in load_decisions(ws)] == [
        "Candidate 1",
        "Candidate 2",
    ]


def test_extract_skips_unparseable_selection_and_keeps_going(
    tmp_path, capsys, monkeypatch
):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [
            {
                "title": "Only one",
                "decision": "dec",
                "tags": [],
                "affected_files": [],
            }
        ]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "oops")
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    assert "Silenced exception" in capsys.readouterr().out
    assert load_decisions(ws) == []


def test_extract_unverified_candidate_is_skipped_unless_confirmed(
    tmp_path, capsys, monkeypatch
):
    """A warned candidate must not be recorded without an explicit yes."""
    ws = tmp_path
    (ws / "analysis.md").write_text(
        "# Analysis\n\n## Verification Report\n\n`fake_symbol` unverified.\n",
        encoding="utf-8",
    )
    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [
            {
                "title": "Uses fake_symbol",
                "context": "refers to fake_symbol",
                "decision": "dec",
                "tags": [],
                "affected_files": [],
            }
        ]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(
        decide_module, "read_input", lambda *a, **k: "1", raising=False
    )
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    monkeypatch.setattr(
        decide_module,
        "auto_choice",
        lambda *a, **k: "n",
        raising=False,
    )

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "unverified claims" in out
    assert "Skipped:" in out
    assert load_decisions(ws) == []


# ── autonomous / discrepancies ───────────────────────────────────────────


def test_autonomous_reports_an_empty_log(tmp_path, capsys):
    assert _run(["autonomous"], _Agent(tmp_path)) is True
    assert "No autonomous decisions recorded yet." in capsys.readouterr().out


def test_autonomous_validates_limit(tmp_path, capsys):
    assert _run(["autonomous", "--limit", "x"], _Agent(tmp_path)) is True
    assert "needs a number" in capsys.readouterr().out

    assert _run(["autonomous", "--limit", "0"], _Agent(tmp_path)) is True
    assert "at least 1" in capsys.readouterr().out


def test_autonomous_shows_recent_entries(tmp_path, capsys):
    ws = tmp_path
    record_autonomous_decisions(
        ws, [{"title": "Self-chosen refactor", "decision": "d"}]
    )

    assert _run(["autonomous"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Self-chosen refactor" in out
    assert "autonomous decision(s) recorded" in out


def test_discrepancies_reports_an_empty_ledger(tmp_path, capsys):
    assert _run(["discrepancies"], _Agent(tmp_path)) is True
    assert "No discrepancies recorded." in capsys.readouterr().out


def test_discrepancies_prints_record_and_suggestion(tmp_path, capsys):
    ws = tmp_path
    decision_id = add_decision(ws, title="Keep writes local", decision="d")["id"]
    record_discrepancy(
        ws,
        {
            "decision_id": decision_id,
            "discrepancy_type": "blocked_action",
            "severity": "error",
            "action_tool": "write_file",
            "suggestion": "do not touch this path",
        },
    )

    assert _run(["discrepancies"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert decision_id in out
    assert "blocked_action" in out
    assert "write_file" in out
    assert "do not touch this path" in out


def test_discrepancies_severity_filter_excludes_other_records(tmp_path, capsys):
    ws = tmp_path
    decision_id = add_decision(ws, title="Keep writes local", decision="d")["id"]
    record_discrepancy(
        ws,
        {
            "decision_id": decision_id,
            "discrepancy_type": "blocked_action",
            "severity": "warning",
            "action_tool": "write_file",
            "suggestion": "s",
        },
    )

    assert _run(["discrepancies", "--severity", "error"], _Agent(ws)) is True

    assert "No discrepancies recorded." in capsys.readouterr().out


# ── remaining branches (name, check stdin, resolve, apply, extract stop) ──


def test_name_property_is_decide():
    assert DecideCommand().name == "decide"


def test_check_reads_multiline_text_from_stdin_and_reports_overlap(
    tmp_path, capsys, monkeypatch
):
    """``decide check`` with no ``--text`` reads lines until a blank one, then
    runs the overlap + contradiction check against the ledger."""
    ws = tmp_path
    decision_id = add_decision(
        ws, title="Keep a.py local", decision="d", affected_files=[_file(ws, "a.py")]
    )["id"]

    import agent_core.commands.decide_cmd as decide_module

    replies = iter(["We should keep a.py local.", ""])
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: next(replies))

    async def _fast(*a, **k):
        return "checked ok"

    monkeypatch.setattr(decide_module, "check_contradictions_fast", _fast)

    assert _run(["check"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Paste your decision idea" in out
    assert f"Tag/file overlap detected with: #{decision_id}" in out
    assert "Checking for contradictions..." in out
    assert "checked ok" in out


def test_check_stops_when_stop_requested_during_stdin_read(
    tmp_path, capsys, monkeypatch
):
    ws = tmp_path
    add_decision(ws, title="Existing", decision="d")

    import agent_core.commands.decide_cmd as decide_module

    replies = iter(["some idea", ""])
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: next(replies))
    monkeypatch.setattr(decide_module, "stop_requested", lambda *a, **k: True)

    assert _run(["check"], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert "Paste your decision idea" in out
    assert "Checking for contradictions..." not in out


def test_resolve_success_path_prints_result(tmp_path, capsys, monkeypatch):
    ws = tmp_path
    id1 = add_decision(ws, title="One", decision="d")["id"]
    id2 = add_decision(ws, title="Two", decision="d")["id"]

    import agent_core.commands.decide_cmd as decide_module

    async def _resolve(agent, d1, d2):
        return "reconciled both records"

    monkeypatch.setattr(decide_module, "resolve_contradictions", _resolve)

    assert _run(["resolve", id1, id2], _Agent(ws)) is True

    out = capsys.readouterr().out
    assert f"Resolving #{id1} vs #{id2}..." in out
    assert "reconciled both records" in out


def test_apply_rejects_a_non_numeric_threshold(tmp_path, capsys):
    assert _run(["apply", "--threshold", "abc"], _Agent(tmp_path)) is True
    assert "--threshold needs a number" in capsys.readouterr().out


def test_apply_rejects_an_out_of_range_threshold(tmp_path, capsys):
    assert _run(["apply", "--threshold", "2"], _Agent(tmp_path)) is True
    assert "--threshold must be between 0 and 1" in capsys.readouterr().out


def test_extract_stops_when_stop_requested_at_selection(
    tmp_path, capsys, monkeypatch
):
    ws = tmp_path
    (ws / "analysis.md").write_text("# Analysis\n", encoding="utf-8")

    import agent_core.commands.decide_cmd as decide_module

    async def _candidates(*a, **k):
        return [{"title": "Candidate one", "decision": "dec", "tags": []}]

    monkeypatch.setattr(decide_module, "extract_from_analysis", _candidates)
    monkeypatch.setattr(decide_module, "read_input", lambda *a, **k: "1")
    monkeypatch.setattr(decide_module, "stop_requested", lambda *a, **k: True)

    assert _run(["extract", "--from", "analysis.md"], _Agent(ws)) is True

    assert load_decisions(ws) == []
    assert "Recorded #" not in capsys.readouterr().out


def test_improve_reports_analysis_failure_without_traceback(
    tmp_path, capsys, monkeypatch
):
    import agent_core.decision_improvement as improvement

    def _boom(*a, **k):
        raise RuntimeError("ledger unreadable")

    monkeypatch.setattr(improvement, "collect_proposals", _boom)

    assert _run(["improve"], _Agent(tmp_path)) is True

    assert "Decision improvement analysis failed: ledger unreadable" in (
        capsys.readouterr().out
    )


# ── revalidate ──────────────────────────────────────────────────────────


def _meta_ledger(ws, records) -> None:
    import json

    (ws / ".decisions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def _meta_record(decision_id: str, warnings: list[str]) -> dict:
    return {
        "id": decision_id,
        "date": "2026-01-01T00:00:00+00:00",
        "title": f"d{decision_id}",
        "context": "",
        "decision": "d",
        "rationale": "",
        "affected_files": [],
        "contradictions": [],
        "status": "active",
        "meta_warnings": list(warnings),
    }


def test_revalidate_reports_cleared_warnings_without_writing(tmp_path, capsys):
    (tmp_path / "plan_proposed.md").write_text("x", encoding="utf-8")
    _meta_ledger(
        tmp_path,
        [_meta_record("080", ["Repeats unverified claim reference: plan_proposed.md"])],
    )

    assert _run(["revalidate"], _Agent(tmp_path)) is True

    out = capsys.readouterr().out
    assert "#080  d080" in out
    assert "cleared: Repeats unverified claim reference: plan_proposed.md" in out
    assert "--apply to drop the cleared warnings" in out
    assert load_decisions(tmp_path)[0]["meta_warnings"] == [
        "Repeats unverified claim reference: plan_proposed.md"
    ]


def test_revalidate_apply_drops_only_the_cleared_warning(tmp_path, capsys):
    (tmp_path / "decisions.json").write_text("{}", encoding="utf-8")
    _meta_ledger(
        tmp_path,
        [
            _meta_record(
                "084",
                [
                    "Affected file does not exist in workspace: .plans.json",
                    "Repeats unverified claim reference: decisions.json",
                ],
            )
        ],
    )

    assert _run(["revalidate", "--apply"], _Agent(tmp_path)) is True

    out = capsys.readouterr().out
    assert "kept:    Affected file does not exist in workspace: .plans.json" in out
    assert "1 meta_warning(s) remain" in out
    assert load_decisions(tmp_path)[0]["meta_warnings"] == [
        "Affected file does not exist in workspace: .plans.json"
    ]


def test_revalidate_reports_when_nothing_cleared(tmp_path, capsys):
    _meta_ledger(
        tmp_path,
        [_meta_record("001", ["Repeats unverified claim reference: ghost.py"])],
    )

    assert _run(["revalidate"], _Agent(tmp_path)) is True

    out = capsys.readouterr().out
    assert "still apply to the workspace" in out
    assert load_decisions(tmp_path)[0]["meta_warnings"] == [
        "Repeats unverified claim reference: ghost.py"
    ]
