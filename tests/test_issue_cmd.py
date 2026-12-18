"""Characterization + regression tests for `issue` (agent_core/commands/issue_cmd.py).

`issue` is the human-facing ledger over ``.issues.json`` (mirrors `review`).
It had NO test reference at all before this file, so the contract pinned here is
the one the REPL actually relies on:

* every mutating subcommand (add/resolve/note/update/promote) is blocked in
  plan mode — the read-only session contract;
* ``issue add`` is IDEMPOTENT (the id derives from category+location, so a
  re-add reports "Already tracked" instead of duplicating the record);
* flag parsing (``--title/--approach/--level/--severity/--note``) keeps the
  values it was given, and ``--level`` only accepts digits;
* ``issue autonomy`` reflects ``AGENT_AUTONOMY_LEVEL`` and falls back to the
  store default for a non-numeric value (including ``-1``);
* a missing / malformed subcommand prints usage and returns True (the REPL
  keeps running) rather than raising.
"""

import asyncio

import pytest

from agent_core.commands.issue_cmd import IssueCommand
from agent_core.modes import MODE_BUILD, MODE_PLAN
from harnessfix import issues as issue_store


class _Agent:
    """Minimal stand-in: the command only reads ``agent.mode``."""

    def __init__(self, mode: str = MODE_BUILD):
        self.mode = mode


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    """Isolate the ledger to this test's tmp_path and keep Kanban sync off.

    The autouse conftest fixture already points ``ISSUES_PATH`` at a session
    sandbox; this narrows it further so a test can assert on the exact file it
    wrote.  ``_should_sync`` is stubbed off so no outbox entry is enqueued.
    """
    path = tmp_path / ".issues.json"
    monkeypatch.setattr(issue_store, "ISSUES_PATH", path)
    monkeypatch.setattr(issue_store, "_should_sync", lambda: False)
    return path


def _run(args, agent=None):
    """Invoke the command and return its boolean result."""
    agent = agent or _Agent()
    return asyncio.run(IssueCommand().execute(args, agent))


# ── dispatch / help ─────────────────────────────────────────────────────


def test_no_args_prints_help_and_keeps_running(capsys):
    assert _run([]) is True
    assert "issue add" in capsys.readouterr().out


def test_unknown_subcommand_reports_error_and_keeps_running(capsys):
    assert _run(["bogus"]) is True
    assert "Unknown issue subcommand: bogus" in capsys.readouterr().out


def test_name_and_help_text_are_registered():
    cmd = IssueCommand()
    assert cmd.name == "issue"
    assert "issue autonomy" in cmd.help_text


# ── add ─────────────────────────────────────────────────────────────────


def test_add_persists_issue_with_parsed_flags(ledger, capsys):
    _run(
        [
            "add",
            "bug",
            "agent_core/foo.py:12",
            "--title",
            "boom",
            "--approach",
            "guard it",
            "--level",
            "2",
            "--severity",
            "high",
        ]
    )
    assert "Added" in capsys.readouterr().out

    issues = issue_store.load_issues()
    assert len(issues) == 1
    it = issues[0]
    assert it["category"] == "bug"
    assert it["title"] == "boom"
    assert it["locations"] == ["agent_core/foo.py:12"]
    assert it["suggested_approach"] == "guard it"
    assert it["autonomy_level"] == 2
    assert it["severity"] == "high"
    assert it["status"] == "open"


def test_add_defaults_title_to_category_and_level_to_store_default(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:1"])
    capsys.readouterr()

    it = issue_store.load_issues()[0]
    assert it["title"] == "bug"
    assert it["autonomy_level"] == issue_store.DEFAULT_AUTONOMY_LEVEL
    assert it["severity"] == "low"
    assert it["suggested_approach"] == ""


def test_add_is_idempotent_same_category_and_location(ledger, capsys):
    args = ["add", "bug", "agent_core/foo.py:7"]
    _run(args)
    first = capsys.readouterr().out
    _run(args)
    second = capsys.readouterr().out

    assert "Added" in first
    assert "Already tracked" in second
    assert len(issue_store.load_issues()) == 1


def test_add_non_numeric_level_falls_back_to_default(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:2", "--level", "high"])
    capsys.readouterr()
    assert (
        issue_store.load_issues()[0]["autonomy_level"]
        == issue_store.DEFAULT_AUTONOMY_LEVEL
    )


def test_add_requires_category_and_location(ledger, capsys):
    _run(["add", "bug"])
    out = capsys.readouterr().out
    assert "Usage: issue add" in out
    assert issue_store.load_issues() == []


def test_add_is_blocked_in_plan_mode(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:3"], agent=_Agent(MODE_PLAN))
    assert "blocked in plan mode" in capsys.readouterr().out
    assert issue_store.load_issues() == []


# ── list / show ─────────────────────────────────────────────────────────


def test_list_on_empty_ledger_says_so(ledger, capsys):
    _run(["list"])
    assert "No issues in .issues.json" in capsys.readouterr().out


def test_list_shows_row_and_open_count(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:5"])
    capsys.readouterr()
    _run(["list"])
    out = capsys.readouterr().out
    assert "iss-bug-agent_core_foo_py_5" in out
    assert "1 total" in out
    assert "AGENT_AUTONOMY_LEVEL" in out


def test_show_requires_an_id(ledger, capsys):
    _run(["show"])
    assert "Usage: issue show <id>" in capsys.readouterr().out


def test_show_unknown_id_prints_not_found(ledger, capsys):
    _run(["show", "iss-missing"])
    assert "No issue iss-missing" in capsys.readouterr().out


def test_show_prints_record_fields(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:9", "--title", "t"])
    capsys.readouterr()
    issue_id = issue_store.load_issues()[0]["id"]

    _run(["show", issue_id])
    out = capsys.readouterr().out
    assert f"id: {issue_id}" in out
    assert "title: t" in out
    assert "status: open" in out


# ── resolve ─────────────────────────────────────────────────────────────


def test_resolve_marks_status_and_stamps_resolved_at(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:11"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["resolve", issue_id, "--note", "fixed in PR"])
    assert f"Resolved {issue_id} as resolved" in capsys.readouterr().out

    it = issue_store.load_issues()[0]
    assert it["status"] == "resolved"
    assert it["resolved_at"] is not None
    assert "fixed in PR" in it["evidence"]


def test_resolve_accepts_explicit_disposition(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:13"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["resolve", issue_id, "wontfix"])
    assert f"Resolved {issue_id} as wontfix" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["status"] == "wontfix"


def test_resolve_unknown_id_errors(ledger, capsys):
    _run(["resolve", "iss-nope"])
    assert "No issue iss-nope" in capsys.readouterr().out


def test_resolve_requires_an_id(ledger, capsys):
    _run(["resolve"])
    assert "Usage: issue resolve" in capsys.readouterr().out


def test_resolve_is_blocked_in_plan_mode(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:14"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["resolve", issue_id], agent=_Agent(MODE_PLAN))
    assert "blocked in plan mode" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["status"] == "open"


# ── note / update ───────────────────────────────────────────────────────


def test_note_appends_to_evidence(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:15"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["note", issue_id, "half", "way"])
    capsys.readouterr()

    it = issue_store.load_issues()[0]
    assert "half way" in it["evidence"]
    assert it["status"] == "open"


def test_note_requires_text(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:16"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["note", issue_id])
    assert "Usage: issue note" in capsys.readouterr().out


def test_note_whitespace_only_text_reports_usage(ledger, capsys):
    """A blank note must not write an empty ``[note]`` line into the ledger."""
    _run(["add", "bug", "agent_core/foo.py:26"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["note", issue_id, "   "])
    assert "Usage: issue note" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["evidence"] == ""


def test_note_on_unknown_issue_reports_it(ledger, capsys):
    _run(["note", "iss-nope", "hello"])
    assert "no such issue" in capsys.readouterr().out


def test_note_is_blocked_in_plan_mode(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:17"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["note", issue_id, "text"], agent=_Agent(MODE_PLAN))
    assert "blocked in plan mode" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["evidence"] == ""


def test_update_sets_evidence_approach_and_status(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:18"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(
        [
            "update",
            issue_id,
            "--evidence",
            "trace shows it",
            "--approach",
            "add guard",
            "--status",
            "working",
        ]
    )
    assert f"updated {issue_id}" in capsys.readouterr().out

    it = issue_store.load_issues()[0]
    assert it["evidence"] == "trace shows it"
    assert it["suggested_approach"] == "add guard"
    assert it["status"] == "working"


def test_update_appends_note_flag_to_evidence(ledger, capsys):
    """``--note`` on update lands in the evidence trail (intermediate milestone)."""
    _run(["add", "bug", "agent_core/foo.py:27"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["update", issue_id, "--note", "milestone reached"])
    capsys.readouterr()

    assert "milestone reached" in issue_store.load_issues()[0]["evidence"]


def test_update_requires_an_id(ledger, capsys):
    _run(["update"])
    assert "Usage: issue update" in capsys.readouterr().out


def test_update_unknown_id_reports_it(ledger, capsys):
    _run(["update", "iss-nope", "--status", "working"])
    assert "no such issue" in capsys.readouterr().out


def test_update_is_blocked_in_plan_mode(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:19"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["update", issue_id, "--status", "working"], agent=_Agent(MODE_PLAN))
    assert "blocked in plan mode" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["status"] == "open"


# ── promote ─────────────────────────────────────────────────────────────


def test_promote_sets_autonomy_level(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:20"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["promote", issue_id, "2"])
    assert f"promoted {issue_id} to autonomy_level=2" in capsys.readouterr().out
    assert issue_store.load_issues()[0]["autonomy_level"] == 2


def test_promote_rejects_out_of_range_level(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:21"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["promote", issue_id, "9"])
    assert "invalid autonomy_level" in capsys.readouterr().out
    assert (
        issue_store.load_issues()[0]["autonomy_level"]
        == issue_store.DEFAULT_AUTONOMY_LEVEL
    )


def test_promote_requires_numeric_level(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:22"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["promote", issue_id, "high"])
    assert "Usage: issue promote" in capsys.readouterr().out


def test_promote_is_blocked_in_plan_mode(ledger, capsys):
    _run(["add", "bug", "agent_core/foo.py:23"])
    issue_id = issue_store.load_issues()[0]["id"]
    capsys.readouterr()

    _run(["promote", issue_id, "2"], agent=_Agent(MODE_PLAN))
    assert "blocked in plan mode" in capsys.readouterr().out
    assert (
        issue_store.load_issues()[0]["autonomy_level"]
        == issue_store.DEFAULT_AUTONOMY_LEVEL
    )


# ── autonomy ────────────────────────────────────────────────────────────


def test_autonomy_reports_store_default_when_env_unset(ledger, capsys, monkeypatch):
    monkeypatch.delenv("AGENT_AUTONOMY_LEVEL", raising=False)
    _run(["autonomy"])
    assert (
        f"AGENT_AUTONOMY_LEVEL = {issue_store.DEFAULT_AUTONOMY_LEVEL}"
        in capsys.readouterr().out
    )


def test_autonomy_reads_env_override(ledger, capsys, monkeypatch):
    monkeypatch.setenv("AGENT_AUTONOMY_LEVEL", "2")
    _run(["autonomy"])
    assert "AGENT_AUTONOMY_LEVEL = 2" in capsys.readouterr().out


@pytest.mark.parametrize("raw", ["", "abc", "-1"])
def test_autonomy_non_numeric_env_falls_back_to_default(
    ledger, capsys, monkeypatch, raw
):
    monkeypatch.setenv("AGENT_AUTONOMY_LEVEL", raw)
    _run(["autonomy"])
    assert (
        f"AGENT_AUTONOMY_LEVEL = {issue_store.DEFAULT_AUTONOMY_LEVEL}"
        in capsys.readouterr().out
    )


def test_list_open_count_honours_autonomy_cap(ledger, capsys, monkeypatch):
    """A level-2 issue is not 'open' under the default level-1 cap."""
    _run(["add", "bug", "agent_core/foo.py:24", "--level", "2"])
    capsys.readouterr()
    monkeypatch.setenv("AGENT_AUTONOMY_LEVEL", "1")

    _run(["list"])
    out = capsys.readouterr().out
    assert "1 total; 0 open at or below AGENT_AUTONOMY_LEVEL=1" in out
