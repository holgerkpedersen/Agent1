"""Characterization + regression tests for ``kanban`` (commands/kanban_cmd.py).

``agent_core/commands/kanban_cmd.py`` had **0% coverage**: no test ever called
the REPL command, so every dispatch branch, flag parse and plan-mode guard was
unpinned.  This file pins the contract the REPL relies on:

* ``execute`` always returns True (the REPL keeps running) — help, unknown
  subcommand, bad flags and errors included;
* every MUTATING subcommand is blocked in plan mode and the guard runs BEFORE
  the harness is called (a blocked command must have no side effect);
* flag parsing is forgiving: an unparseable ``--limit`` falls back to 10, a
  ``--``-prefixed token is never mistaken for a board id, and ``--only``
  rejects anything but all/dead/broken;
* ``card`` with no resolvable key prints the link warnings instead of raising;
* ``purge`` previews by default and only writes on ``apply``;
* claim/takeover/release resolve the bridge key first and report a missing
  key as an error rather than claiming nothing.

The harness modules are stubbed, so these are pure command-layer tests.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent_core.commands.kanban_cmd import KanbanCommand
from agent_core.modes import MODE_BUILD, MODE_PLAN

ki = __import__("harnessfix.kanban_inspect", fromlist=["x"])
kp = __import__("harnessfix.kanban_purge", fromlist=["x"])


class _Agent:
    """Only what the ``kanban`` command reads off the agent."""

    def __init__(self, mode: str = MODE_BUILD) -> None:
        self.mode = mode


def _run(args: list[str], mode: str = MODE_BUILD) -> bool:
    return asyncio.run(KanbanCommand().execute(args, _Agent(mode)))


@pytest.fixture()
def spy(monkeypatch):
    """Replace a harness function and record its calls."""

    def install(module, name, result):
        calls: list[tuple] = []

        def fake(*a, **kw):
            calls.append((a, kw))
            return result

        monkeypatch.setattr(module, name, fake)
        return calls

    return install


# ── dispatch / help ─────────────────────────────────────────────────────


def test_name_and_help_text_are_registered():
    cmd = KanbanCommand()
    assert cmd.name == "kanban"
    assert "kanban card" in cmd.help_text


def test_no_args_prints_help_and_keeps_running(capsys):
    assert _run([]) is True
    out = capsys.readouterr().out
    assert "kanban purge backups" in out


@pytest.mark.parametrize("flag", ["help", "-h", "--help"])
def test_help_flags_print_help(flag, capsys):
    assert _run([flag]) is True
    assert "kanban sync-descriptions" in capsys.readouterr().out


def test_unknown_subcommand_reports_error_and_keeps_running(capsys):
    assert _run(["bogus"]) is True
    assert "Unknown kanban subcommand: bogus" in capsys.readouterr().out


def test_subcommand_is_case_insensitive(spy, capsys):
    calls = spy(ki, "status_summary", {"ok": True})
    assert _run(["STATUS"]) is True
    assert len(calls) == 1


# ── read-only subcommands ───────────────────────────────────────────────


def test_status_shows_the_summary(spy, capsys):
    spy(ki, "status_summary", {"active_board": "agent1"})
    assert _run(["status"]) is True
    assert '"active_board": "agent1"' in capsys.readouterr().out


def test_keys_shows_the_anatomy(spy, capsys):
    spy(ki, "key_anatomy", [{"name": "card_id"}])
    assert _run(["keys"]) is True
    assert "card_id" in capsys.readouterr().out


def test_queue_defaults_to_limit_ten(spy):
    calls = spy(ki, "queue_status", {})
    _run(["queue"])
    assert calls == [((), {"limit": 10})]


def test_queue_reads_the_limit_flag(spy):
    calls = spy(ki, "queue_status", {})
    _run(["queue", "--limit", "3"])
    assert calls == [((), {"limit": 3})]


@pytest.mark.parametrize("tail", [["--limit"], ["--limit", "abc"], []])
def test_queue_falls_back_to_ten_on_a_bad_limit(tail, spy):
    calls = spy(ki, "queue_status", {})
    _run(["queue", *tail])
    assert calls == [((), {"limit": 10})]


def test_board_uses_the_first_plain_token_as_board_id(spy):
    calls = spy(ki, "board_view", {})
    _run(["board", "second"])
    assert calls == [(("second",), {})]


def test_board_ignores_a_flag_as_board_id(spy):
    calls = spy(ki, "board_view", {})
    _run(["board"])
    assert calls == [((None,), {})]


def test_board_does_not_treat_a_flag_as_a_board_id(spy):
    calls = spy(ki, "board_view", {})
    _run(["board", "--json"])
    assert calls == [((None,), {})]


# ── card ────────────────────────────────────────────────────────────────


def test_card_without_a_key_prints_usage(capsys):
    assert _run(["card"]) is True
    assert "Usage: kanban card" in capsys.readouterr().out


def test_card_reports_an_unresolvable_key_with_its_warnings(spy, capsys):
    spy(
        ki,
        "issue_view",
        {"link": {"card_id": None, "issue_id": None, "warnings": ["no map entry"]}},
    )
    _run(["card", "mystery"])
    out = capsys.readouterr().out
    assert "No bridge key matches 'mystery'" in out
    assert "no map entry" in out


def test_card_renders_issue_card_queue_and_work_log(spy, capsys):
    spy(
        ki,
        "issue_view",
        {
            "link": {
                "input": "card-1",
                "kind": "card-id",
                "card_id": "card-1",
                "issue_id": "iss-1",
                "hops": ["card-1 -> iss-1"],
                "warnings": [],
            },
            "issue": {
                "id": "iss-1",
                "title": "wire it",
                "status": "open",
                "severity": "high",
                "autonomy_level": 2,
                "locations": ["a.py:1", "b.py:2"],
            },
            "card": {
                "id": "card-1",
                "title": "wire it",
                "frame_title": "On-going",
                "status": "in_progress",
            },
            "queue": [
                {
                    "direction": "to_agent1",
                    "message": {"seq": 7, "op": "card_update", "retry_count": 2},
                }
            ],
            "work_log": [
                {
                    "created_at": "2026-01-01T00:00:00Z",
                    "issue_id": "iss-1",
                    "status": "in-progress",
                    "title": "wire it",
                    "resolved_at": "2026-01-02T00:00:00Z",
                    "evidence": "a.py:1\n\nb.py:2",
                    "suggested_approach": "do it",
                }
            ],
        },
    )
    spy(ki, "composed_description", "line one\nline two")

    _run(["card", "card-1"])

    out = capsys.readouterr().out
    assert "card-1 (card-id)" in out
    assert "card-1 -> iss-1" in out
    assert "iss-1" in out
    assert "a.py:1; b.py:2" in out
    assert "On-going" in out
    assert "| line one" in out and "| line two" in out
    assert "queued about this key: 1" in out
    assert "retry=2" in out
    assert "work log     : 1 record(s)" in out
    assert "resolved : 2026-01-02T00:00:00Z" in out
    assert "evidence | a.py:1" in out
    assert "approach | do it" in out


def test_card_says_so_when_no_work_record_is_linked(spy, capsys):
    spy(
        ki,
        "issue_view",
        {
            "link": {"input": "iss-1", "kind": "issue-id", "issue_id": "iss-1"},
            "issue": {"id": "iss-1", "title": "t", "locations": []},
            "card": None,
            "queue": [],
            "work_log": [],
        },
    )
    spy(ki, "composed_description", "")

    _run(["card", "iss-1"])

    out = capsys.readouterr().out
    assert "no Agent1 work records linked to this card" in out
    assert "description" not in out


def test_card_prints_link_warnings_even_when_the_key_resolves(spy, capsys):
    """A resolved key can still carry a warning (e.g. a stale hop)."""
    spy(
        ki,
        "issue_view",
        {
            "link": {
                "input": "card-1",
                "kind": "card-id",
                "card_id": "card-1",
                "issue_id": "iss-1",
                "hops": [],
                "warnings": ["issue iss-1 is closed"],
            },
            "issue": {"id": "iss-1", "title": "t", "locations": []},
            "card": None,
            "queue": [],
            "work_log": [],
        },
    )
    spy(ki, "composed_description", "")

    _run(["card", "card-1"])

    assert "WARNING    : issue iss-1 is closed" in capsys.readouterr().out


def test_card_full_dumps_the_whole_view(spy, capsys):
    view = {
        "link": {"input": "iss-1", "kind": "issue-id", "issue_id": "iss-1"},
        "issue": {"id": "iss-1", "title": "t", "locations": []},
        "card": None,
        "queue": [],
        "work_log": [],
        "extra": {"nested": 1},
    }
    spy(ki, "issue_view", view)
    spy(ki, "composed_description", "")

    _run(["card", "iss-1", "--full"])

    out = capsys.readouterr().out
    assert '"nested": 1' in out


def test_card_joins_a_multi_word_title_and_skips_flags(spy, capsys):
    calls = spy(
        ki,
        "issue_view",
        {"link": {"input": "my card", "kind": "title", "issue_id": "iss-1"}},
    )
    spy(ki, "composed_description", "")

    _run(["card", "my", "--full", "card"])

    assert calls[0][0] == ("my card",)
    assert "my card (title)" in capsys.readouterr().out


# ── start ───────────────────────────────────────────────────────────────


def test_start_is_blocked_in_plan_mode(capsys):
    assert _run(["start", "card-1"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_start_without_a_key_prints_usage(capsys):
    assert _run(["start"]) is True
    assert "Usage: kanban start" in capsys.readouterr().out


def test_start_passes_the_note_to_the_harness(spy, capsys):
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "card-1", "--note", "taking this one"])
    assert calls == [(("card-1",), {"note": "taking this one"})]
    assert '"started": true' in capsys.readouterr().out


def test_start_note_flag_without_a_value_sends_no_note(spy):
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "card-1", "--note"])
    assert calls == [(("card-1",), {"note": ""})]


def test_start_note_value_never_leaks_into_the_card_key(spy):
    """Regression: ``--note`` is the one flag with a value, so its value used
    to be joined into the key (``card-1 taking this one``) and matched no card.
    """
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "card-1", "--note", "taking this one"])
    (key,), kwargs = calls[0]
    assert key == "card-1"
    assert kwargs["note"] == "taking this one"


def test_start_accepts_the_note_equals_form(spy):
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "card-1", "--note=quick fix"])
    assert calls == [(("card-1",), {"note": "quick fix"})]


def test_start_strips_the_repl_kept_quotes_off_the_note(spy):
    """The REPL tokenizes with ``shlex.split(posix=False)``, keeping quotes."""
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "card-1", "--note", '"two words"'])
    assert calls[0][1]["note"] == "two words"


def test_start_works_when_the_note_comes_before_the_key(spy):
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "--note", "a note", "card-1"])
    assert calls == [(("card-1",), {"note": "a note"})]


def test_start_with_only_a_note_reports_the_usage(spy, capsys):
    calls = spy(ki, "start_card_work", {"started": True})
    _run(["start", "--note", "a note"])
    assert calls == []
    assert "Usage: kanban start" in capsys.readouterr().out


# ── sync-descriptions ───────────────────────────────────────────────────


def test_sync_descriptions_is_blocked_in_plan_mode(capsys):
    assert _run(["sync-descriptions"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_sync_descriptions_writes_by_default_and_counts_only_real_updates(spy, capsys):
    calls = spy(
        ki,
        "sync_descriptions",
        [
            {"action": "updated", "issue": "a"},
            {"action": "skipped", "issue": "b"},
            {"action": "updated", "issue": "c"},
        ],
    )

    _run(["sync-descriptions"])

    assert calls == [((), {"dry_run": False})]
    out = capsys.readouterr().out
    assert '"dry_run": false' in out
    assert '"updated": 2' in out


def test_sync_descriptions_honours_dry_run(spy):
    calls = spy(ki, "sync_descriptions", [])
    _run(["sync-descriptions", "--dry-run"])
    assert calls == [((), {"dry_run": True})]


# ── backfill-links ──────────────────────────────────────────────────────


def test_backfill_links_is_blocked_in_plan_mode(capsys):
    assert _run(["backfill-links"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_backfill_links_forwards_its_flags(spy, capsys):
    calls = spy(
        ki,
        "backfill_card_links",
        {
            "created": 1,
            "results": [
                {"action": "skipped", "card_id": "c-junk", "title": "x",
                 "reason": "fixture junk"},
                {"action": "created", "card_id": "c-real", "title": "work"},
            ],
        },
    )

    _run(["backfill-links", "--board", "second", "--apply-closed"])

    assert calls[0][1] == {
        "dry_run": False,
        "board_id": "second",
        "apply_closed": True,
    }
    out = capsys.readouterr().out
    assert "skipped c-junk" in out
    assert "fixture junk" in out
    assert '"created": 1' in out
    # The per-card results are printed, not re-dumped as JSON.
    assert '"results"' not in out


def test_backfill_links_dry_run_is_off_by_default_and_board_is_optional(spy):
    calls = spy(ki, "backfill_card_links", {"results": []})
    _run(["backfill-links", "--dry-run"])
    assert calls[0][1] == {
        "dry_run": True,
        "board_id": None,
        "apply_closed": False,
    }


def test_backfill_links_board_flag_without_a_value_is_none(spy):
    calls = spy(ki, "backfill_card_links", {"results": []})
    _run(["backfill-links", "--board"])
    assert calls[0][1]["board_id"] is None


# ── repair-links ────────────────────────────────────────────────────────


def test_repair_links_preview_still_works_in_plan_mode(spy, capsys):
    calls = spy(ki, "repair_links", {"refused": None, "results": []})
    assert _run(["repair-links"], MODE_PLAN) is True
    assert calls[0][1]["dry_run"] is True


def test_repair_links_apply_is_blocked_in_plan_mode(capsys):
    assert _run(["repair-links", "--apply"], MODE_PLAN) is True
    out = capsys.readouterr().out
    assert "blocked in plan mode" in out
    assert "preview still works" in out


def test_repair_links_apply_writes(spy):
    calls = spy(ki, "repair_links", {"refused": None, "results": []})
    _run(["repair-links", "--apply"])
    assert calls[0][1]["dry_run"] is False


def test_repair_links_rejects_an_unknown_only_value(spy, capsys):
    calls = spy(ki, "repair_links", {"refused": None, "results": []})
    _run(["repair-links", "--only", "sideways"])
    assert calls == []
    assert "--only must be all, dead or broken" in capsys.readouterr().out


@pytest.mark.parametrize("only", ["all", "dead", "broken"])
def test_repair_links_accepts_the_three_only_values(only, spy):
    calls = spy(ki, "repair_links", {"refused": None, "results": []})
    _run(["repair-links", "--only", only])
    assert calls[0][1]["only"] == only


def test_repair_links_only_flag_without_a_value_means_all(spy):
    calls = spy(ki, "repair_links", {"refused": None, "results": []})
    _run(["repair-links", "--only"])
    assert calls[0][1]["only"] == "all"


def test_repair_links_reports_a_refusal_and_forwards_prune_locations(spy, capsys):
    calls = spy(
        ki,
        "repair_links",
        {"refused": "no live card visible", "results": [{"x": 1}], "kept": 3},
    )

    _run(["repair-links", "--prune-locations"])

    assert calls[0][1]["prune_locations"] is True
    out = capsys.readouterr().out
    assert "refused: no live card visible" in out
    assert '"kept": 3' in out
    assert '"results"' not in out


# ── purge ───────────────────────────────────────────────────────────────


def test_purge_backups_lists_the_backup_names(spy, capsys, tmp_path):
    spy(kp, "list_backups", [tmp_path / "board-agent1.json.bak-purge-1"])
    _run(["purge", "backups"])
    out = capsys.readouterr().out
    assert "board-agent1.json.bak-purge-1" in out


def test_purge_scan_says_the_board_is_clean(spy, capsys):
    spy(ki, "load_board", {})
    spy(kp, "plan_purge", {"removed": 0, "kept": 12, "junk": []})
    _run(["purge"])
    out = capsys.readouterr().out
    assert "already clean" in out
    assert "12 real cards kept" in out


def test_purge_scan_previews_without_writing(spy, capsys):
    spy(ki, "load_board", {})
    spy(kp, "plan_purge", {"removed": 2, "kept": 5, "junk": [{"id": "j"}]})
    writes = spy(kp, "apply_purge", {})

    _run(["purge"])

    assert writes == []
    out = capsys.readouterr().out
    assert "2 meaningless card(s)" in out
    assert "kanban purge apply" in out
    assert '"junk"' not in out


def test_purge_honours_the_board_flag(spy):
    calls = spy(ki, "load_board", {})
    spy(kp, "plan_purge", {"removed": 0, "kept": 1, "junk": []})
    _run(["purge", "--board", "second"])
    assert calls[0][0] == ("second",)


def test_purge_apply_is_blocked_in_plan_mode(capsys):
    assert _run(["purge", "apply"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_purge_undo_is_blocked_in_plan_mode(capsys):
    assert _run(["purge", "undo"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_purge_undo_restores_the_board(spy, capsys):
    calls = spy(kp, "restore_board", {"restored": True})
    _run(["purge", "undo"])
    assert calls[0][0] == ("agent1",)
    assert '"restored": true' in capsys.readouterr().out


def test_purge_apply_writes_and_reports(spy, capsys):
    calls = spy(kp, "apply_purge", {"removed": 3})
    _run(["purge", "apply"])
    assert calls[0][0] == ("agent1",)
    assert '"removed": 3' in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc", [ValueError("nothing to purge"), RuntimeError("locked"),
            FileNotFoundError("no board")]
)
def test_purge_apply_reports_a_refusal_instead_of_raising(exc, monkeypatch, capsys):
    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(kp, "apply_purge", boom)

    assert _run(["purge", "apply"]) is True
    assert "kanban purge apply refused" in capsys.readouterr().out


# ── claim ───────────────────────────────────────────────────────────────


def test_claim_is_blocked_in_plan_mode(capsys):
    assert _run(["claim", "card-1"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_claim_without_args_prints_usage(capsys):
    assert _run(["claim"]) is True
    assert "Usage: kanban claim" in capsys.readouterr().out


def test_claim_list_reports_no_claims(monkeypatch, capsys, tmp_path):
    from agent_core.session import identity

    path = tmp_path / "claims.json"
    monkeypatch.setattr(identity, "claims_path", lambda: path)
    monkeypatch.setattr(identity, "_load_claims", lambda p: {})

    _run(["claim", "--list"])

    assert "No card claims in" in capsys.readouterr().out


def test_claim_list_marks_live_and_stale_claims(monkeypatch, capsys):
    from agent_core.session import identity

    claims = {
        "card-1": {"owner": "sess-a", "claimed_at": "2026-01-01T00:00:00Z"},
        "card-2": {"owner": "sess-b", "claimed_at": "2026-01-01T00:00:00Z"},
    }
    monkeypatch.setattr(identity, "_load_claims", lambda p: claims)
    monkeypatch.setattr(identity, "claims_path", lambda: "claims.json")
    monkeypatch.setattr(
        identity, "claim_owner",
        lambda cid: claims[cid] if cid == "card-1" else None,
    )

    _run(["claim", "--list"])

    out = capsys.readouterr().out
    assert "card-1" in out and "LIVE" in out
    assert "card-2" in out and "STALE/remote" in out


def test_claim_reports_an_unresolvable_key(spy, capsys):
    spy(ki, "issue_view", {"link": {"card_id": None}})
    _run(["claim", "mystery"])
    assert "nothing to claim" in capsys.readouterr().out


def test_claim_shows_the_acquired_claim(spy, capsys):
    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    spy(
        __import__("harnessfix.issues", fromlist=["x"]),
        "_claim_for_card",
        (True, {"owner": "sess-a"}),
    )

    _run(["claim", "card", "one"])

    out = capsys.readouterr().out
    assert '"acquired": true' in out
    assert '"card_id": "card-1"' in out


def test_claim_reports_a_live_holder_and_suggests_takeover(spy, capsys):
    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    spy(
        __import__("harnessfix.issues", fromlist=["x"]),
        "_claim_for_card",
        (False, {"owner": "sess-other", "claimed_at": "2026-01-01T00:00:00Z"}),
    )

    _run(["claim", "card-1"])

    out = capsys.readouterr().out
    assert "claimed by session 'sess-other'" in out
    assert "kanban takeover card-1" in out


def test_claim_passes_the_joined_key_to_the_store(spy):
    from harnessfix import issues as issue_store

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    calls = spy(issue_store, "_claim_for_card", (True, {"owner": "sess-a"}))

    _run(["claim", "a", "card", "title"])

    assert calls == [(("card-1", {"id": "a card title"}), {})]


# ── takeover ────────────────────────────────────────────────────────────


def test_takeover_is_blocked_in_plan_mode(capsys):
    assert _run(["takeover", "card-1"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_takeover_without_args_prints_usage(capsys):
    assert _run(["takeover"]) is True
    assert "Usage: kanban takeover" in capsys.readouterr().out


def test_takeover_reports_an_unresolvable_key(spy, capsys):
    spy(ki, "issue_view", {"link": {"card_id": None}})
    _run(["takeover", "mystery"])
    assert "nothing to take over" in capsys.readouterr().out


def test_takeover_reports_a_failed_force_claim(monkeypatch, spy, capsys):
    from agent_core.session import identity

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(identity, "claim_owner", lambda cid: None)
    monkeypatch.setattr(identity, "claim_card", lambda cid, force=False: (False, {}))

    _run(["takeover", "card-1"])

    assert "Takeover failed for card card-1" in capsys.readouterr().out


def test_takeover_names_the_previous_owner_and_enqueues_a_notice(
    monkeypatch, spy, capsys
):
    from agent_core.session import identity

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(
        identity, "claim_owner", lambda cid: {"owner": "sess-other"}
    )
    monkeypatch.setattr(
        identity,
        "claim_card",
        lambda cid, force=False: (
            True,
            {
                "owner": "sess-me",
                "label": "mine",
                "claimed_at": "2026-01-02T00:00:00Z",
            },
        ),
    )

    enqueued: list[dict] = []

    class _Bridge:
        def enqueue(self, msg):
            enqueued.append(msg)

    from harnessfix import issues as issue_store

    monkeypatch.setattr(issue_store, "_get_kanban_bridge", lambda: _Bridge())

    _run(["takeover", "card-1"])

    out = capsys.readouterr().out
    assert "Took over card card-1 (was claimed by 'sess-other')" in out
    assert enqueued[0]["op"] == "card_claimed"
    assert enqueued[0]["payload"]["previous_owner"] == "sess-other"
    assert enqueued[0]["payload"]["system"] == "harnessfix"


def test_takeover_ignores_a_broken_notification(monkeypatch, spy, capsys):
    from agent_core.session import identity
    from harnessfix import issues as issue_store

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(identity, "claim_owner", lambda cid: None)
    monkeypatch.setattr(
        identity, "claim_card", lambda cid, force=False: (True, {"owner": "me"})
    )

    class _Bridge:
        def enqueue(self, msg):
            raise OSError("queue full")

    monkeypatch.setattr(issue_store, "_get_kanban_bridge", lambda: _Bridge())

    assert _run(["takeover", "card-1"]) is True
    assert "Took over card card-1" in capsys.readouterr().out


def test_takeover_with_no_bridge_still_reports(monkeypatch, spy, capsys):
    from agent_core.session import identity
    from harnessfix import issues as issue_store

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(identity, "claim_owner", lambda cid: None)
    monkeypatch.setattr(
        identity, "claim_card", lambda cid, force=False: (True, {"owner": "me"})
    )
    monkeypatch.setattr(issue_store, "_get_kanban_bridge", lambda: None)

    _run(["takeover", "card-1"])

    assert "Took over card card-1" in capsys.readouterr().out


# ── release ─────────────────────────────────────────────────────────────


def test_release_is_blocked_in_plan_mode(capsys):
    assert _run(["release", "card-1"], MODE_PLAN) is True
    assert "blocked in plan mode" in capsys.readouterr().out


def test_release_without_args_prints_usage(capsys):
    assert _run(["release"]) is True
    assert "Usage: kanban release" in capsys.readouterr().out


def test_release_reports_an_unresolvable_key(spy, capsys):
    spy(ki, "issue_view", {"link": {"card_id": None}})
    _run(["release", "mystery"])
    assert "nothing to release" in capsys.readouterr().out


def test_release_confirms_a_released_claim(monkeypatch, spy, capsys):
    from agent_core.session import identity

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(identity, "release_card", lambda cid: True)

    _run(["release", "card-1"])

    assert "Released claim on card card-1" in capsys.readouterr().out


def test_release_says_so_when_nothing_was_held(monkeypatch, spy, capsys):
    from agent_core.session import identity

    spy(ki, "issue_view", {"link": {"card_id": "card-1"}})
    monkeypatch.setattr(identity, "release_card", lambda cid: False)

    _run(["release", "card-1"])

    out = capsys.readouterr().out
    assert "nothing released" in out


# ── helpers ─────────────────────────────────────────────────────────────


def test_show_serialises_non_json_values_instead_of_raising(capsys):
    from agent_core.commands.kanban_cmd import _show

    _show({"path": __import__("pathlib").Path("board.json")})

    assert "board.json" in capsys.readouterr().out


def test_card_id_for_key_returns_none_when_unlinked(spy):
    spy(ki, "issue_view", {"link": {"card_id": None}})
    assert KanbanCommand()._card_id_for_key("mystery") is None


def test_card_output_is_valid_json_for_the_full_view(spy, capsys):
    view = {
        "link": {"input": "iss-1", "kind": "issue-id", "issue_id": "iss-1"},
        "issue": None,
        "card": None,
        "queue": [],
        "work_log": [],
    }
    spy(ki, "issue_view", view)
    spy(ki, "composed_description", "")

    _run(["card", "iss-1", "--full"])

    out = capsys.readouterr().out
    payload = out[out.index("{") :]
    assert json.loads(payload) == view
