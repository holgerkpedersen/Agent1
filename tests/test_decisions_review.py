"""Tests for the decision-ledger health check (decision #054, #080-#087)."""

from agent_core.decisions import (
    STATUS_ARCHIVED,
    STATUS_VOID,
    find_stale_decisions,
    find_open_contradictions,
    find_meta_warnings,
    ledger_health,
    load_decisions,
    revalidate_meta_warnings,
)


def _decision(decision_id: str, files: list[str], **extra) -> dict:
    d = {
        "id": decision_id,
        "title": f"d{decision_id}",
        "affected_files": files,
        "contradictions": [],
    }
    d.update(extra)
    return d


# ── find_stale_decisions (original tests) ──────────────────────────────────


def test_find_stale_decisions_flags_missing_files(tmp_path):
    (tmp_path / "exists.py").write_text("", encoding="utf-8")
    decisions = [
        _decision("001", ["exists.py", "gone.py"]),
        _decision("002", ["also_gone.py"]),
    ]
    stale = find_stale_decisions(tmp_path, decisions)
    assert [d["id"] for d in stale] == ["001", "002"]
    assert stale[0]["_missing_files"] == ["gone.py"]


def test_no_stale_when_all_files_exist(tmp_path):
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b.py").write_text("", encoding="utf-8")
    decisions = [_decision("001", ["a.py", "b.py"])]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_decisions_without_files_are_never_stale(tmp_path):
    decisions = [_decision("001", [])]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_transient_paths_are_not_flagged_stale(tmp_path):
    """Regression (CI): a reference under a gitignored/machine-local tree is not
    a stale file.  Decisions #095/#096/#100 referenced ``.pytest_tmp/...`` test
    scratch paths that exist locally but not on a fresh checkout, which failed
    ``scripts/audit_invariants.py`` on every CI run."""
    decisions = [
        _decision("095", [".pytest_tmp/scratch.py"]),
        _decision("096", ["reports/traces/x.jsonl"]),
        _decision("100", [".docs/2026/x/plan.md", "backups/agent.py"]),
    ]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_machine_local_env_refs_are_not_flagged_stale(tmp_path):
    """Regression (CI): decision #350 is about editing ``.env``.

    ``.env`` is gitignored, so a fresh CI checkout never has it and the audit
    reported #350 as a stale reference on every run.  A gitignored file is
    machine-local state: its absence cannot mean the decision went stale.
    """
    decisions = [_decision("350", [".env"])]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_env_template_is_still_verified(tmp_path):
    """``.env.example`` is TRACKED, so its absence must still be reported."""
    decisions = [_decision("001", [".env.example"])]
    stale = find_stale_decisions(tmp_path, decisions)
    assert [d["id"] for d in stale] == ["001"]


def test_credential_material_is_not_flagged_stale(tmp_path):
    """Gitignored key material is never present in a fresh checkout."""
    decisions = [
        _decision("001", ["deploy/key.pem", "deploy/id_ed25519", "certs/s.pfx"])
    ]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_a_tracked_file_sharing_the_env_prefix_is_still_checked(tmp_path):
    """Only the exact gitignored names are exempt, not every ``.env*``."""
    decisions = [_decision("001", [".envrc"])]
    stale = find_stale_decisions(tmp_path, decisions)
    assert [d["id"] for d in stale] == ["001"]


def test_transient_lookalike_dir_is_still_checked(tmp_path):
    """Only the exact transient directory names are exempt — a real top-level
    file whose name merely starts with one is still verified."""
    decisions = [_decision("001", ["reports_keep.py"])]
    stale = find_stale_decisions(tmp_path, decisions)
    assert [d["id"] for d in stale] == ["001"]


def test_stale_marks_do_not_mutate_ledger_records(tmp_path):
    (tmp_path / "gone.py").write_text("", encoding="utf-8")
    (tmp_path / "gone.py").unlink()
    record = _decision("001", ["gone.py"])
    find_stale_decisions(tmp_path, [record])
    assert "_missing_files" not in record


def test_archived_decision_with_missing_file_is_not_stale(tmp_path):
    """Archived records are historical and must not trip the staleness audit."""
    decisions = [_decision("001", ["gone.py"], status=STATUS_ARCHIVED)]
    assert find_stale_decisions(tmp_path, decisions) == []


def test_void_decision_with_missing_file_is_not_stale(tmp_path):
    """Void records are historical and must not trip the staleness audit."""
    decisions = [_decision("001", ["gone.py"], status=STATUS_VOID)]
    assert find_stale_decisions(tmp_path, decisions) == []


# ── find_open_contradictions ───────────────────────────────────────────────


def test_open_contradictions_flags_unresolved():
    """Decision with unresolved contradictions is flagged."""
    d = _decision(
        "010",
        [],
        contradictions=[
            {"id": "005", "status": "open"},
            {"id": "003", "status": "resolved"},
        ],
    )
    result = find_open_contradictions([d])
    assert len(result) == 1
    assert result[0]["id"] == "010"
    assert result[0]["_open_contradiction_ids"] == ["005"]


def test_open_contradictions_ignores_resolved():
    """Decision with only resolved/superseded contradictions is not flagged."""
    d = _decision(
        "010",
        [],
        contradictions=[
            {"id": "005", "status": "resolved"},
            {"id": "003", "status": "superseded"},
        ],
    )
    assert find_open_contradictions([d]) == []


def test_open_contradictions_ignores_empty_list():
    """Decision with no contradictions is not flagged."""
    d = _decision("010", [], contradictions=[])
    assert find_open_contradictions([d]) == []


def test_open_contradictions_ignores_missing_status():
    """Contradiction dict without status field is treated as open."""
    d = _decision(
        "010",
        [],
        contradictions=[
            {"id": "005"},  # no status field
        ],
    )
    result = find_open_contradictions([d])
    assert len(result) == 1
    assert result[0]["_open_contradiction_ids"] == ["005"]


def test_open_contradictions_does_not_mutate():
    """Original decision dict is not mutated."""
    d = _decision(
        "010",
        [],
        contradictions=[
            {"id": "005", "status": "open"},
        ],
    )
    find_open_contradictions([d])
    assert "_open_contradiction_ids" not in d


# ── find_meta_warnings ─────────────────────────────────────────────────────


def test_meta_warnings_flags_decisions_with_warnings():
    """Decision carrying meta_warnings is flagged."""
    d = _decision(
        "080",
        ["agent.py"],
        meta_warnings=["Repeats unverified claim reference: .plans.json"],
    )
    result = find_meta_warnings([d])
    assert len(result) == 1
    assert result[0]["id"] == "080"
    assert result[0]["_meta_warnings"] == [
        "Repeats unverified claim reference: .plans.json"
    ]


def test_meta_warnings_ignores_empty_warnings():
    """Decision with no meta_warnings is not flagged."""
    d = _decision("001", ["agent.py"])
    assert find_meta_warnings([d]) == []


def test_meta_warnings_does_not_mutate():
    """Original decision dict is not mutated."""
    d = _decision(
        "082",
        ["agent.py"],
        meta_warnings=["some warning"],
    )
    find_meta_warnings([d])
    assert "_meta_warnings" not in d


def test_meta_warnings_multiple_decisions():
    """Multiple flagged decisions are all returned."""
    d1 = _decision("080", ["a.py"], meta_warnings=["warn a"])
    d2 = _decision("082", ["b.py"], meta_warnings=["warn b1", "warn b2"])
    d3 = _decision("001", ["c.py"])  # no warnings
    result = find_meta_warnings([d1, d2, d3])
    assert [d["id"] for d in result] == ["080", "082"]
    assert result[1]["_meta_warnings"] == ["warn b1", "warn b2"]


# ── ledger_health (combined report) ────────────────────────────────────────


def test_ledger_health_combines_stale_and_contradictions(tmp_path):
    """ledger_health returns all three buckets."""
    (tmp_path / "exists.py").write_text("", encoding="utf-8")
    decisions = [
        _decision(
            "001",
            ["exists.py", "gone.py"],
            contradictions=[{"id": "003", "status": "open"}],
        ),
        _decision(
            "080",
            [],
            meta_warnings=["unverified claim"],
        ),
    ]
    report = ledger_health(tmp_path, decisions)
    assert "stale" in report
    assert "open_contradictions" in report
    assert "meta_warnings" in report
    assert len(report["stale"]) == 1
    assert report["stale"][0]["id"] == "001"
    assert len(report["open_contradictions"]) == 1
    assert report["open_contradictions"][0]["id"] == "001"
    assert len(report["meta_warnings"]) == 1
    assert report["meta_warnings"][0]["id"] == "080"


def test_ledger_health_clean(tmp_path):
    """Clean ledger produces empty buckets."""
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    decisions = [_decision("001", ["a.py"])]
    report = ledger_health(tmp_path, decisions)
    assert report["stale"] == []
    assert report["open_contradictions"] == []
    assert report["meta_warnings"] == []


# ── stale refs survive a load (regression, decision #054) ─────────────────

def _store(ws, records) -> None:
    import json

    (ws / ".decisions.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )


def _record(decision_id: str, files: list[str]) -> dict:
    return {
        "id": decision_id,
        "date": "2026-01-01T00:00:00+00:00",
        "title": f"d{decision_id}",
        "context": "",
        "decision": "d",
        "rationale": "",
        "affected_files": files,
        "tags": [],
        "contradictions": [],
        "status": "active",
        "category": "",
    }


def test_load_decisions_keeps_missing_refs_so_review_sees_stale(tmp_path):
    """Regression: ``load_decisions`` pruned non-existent affected_files, so a
    ledger loaded fresh could never look stale and ``decide review`` reported
    "All recorded affected_files exist on disk" for a record whose file is gone
    (decision #054).  The stored claim must survive the load."""
    from agent_core.decisions import load_decisions

    (tmp_path / "gone.py").write_text("x", encoding="utf-8")
    _store(tmp_path, [_record("001", ["gone.py"])])
    (tmp_path / "gone.py").unlink()

    loaded = load_decisions(tmp_path)
    assert loaded[0]["affected_files"] == ["gone.py"]
    stale = find_stale_decisions(tmp_path, loaded)
    assert [d["id"] for d in stale] == ["001"]
    assert stale[0]["_missing_files"] == ["gone.py"]


def test_load_then_save_does_not_erase_missing_refs(tmp_path):
    """Regression: load→save silently deleted stale references from the JSON
    ledger, destroying the evidence review is meant to surface."""
    import json

    from agent_core.decisions import load_decisions, save_decisions

    (tmp_path / "gone.py").write_text("x", encoding="utf-8")
    _store(tmp_path, [_record("001", ["gone.py"])])
    (tmp_path / "gone.py").unlink()

    save_decisions(tmp_path, load_decisions(tmp_path))
    stored = json.loads((tmp_path / ".decisions.json").read_text(encoding="utf-8"))
    assert stored[0]["affected_files"] == ["gone.py"]


def test_ledger_health_reports_stale_from_stored_ledger(tmp_path):
    """End-to-end: ledger_health with no explicit decisions loads the ledger
    and still flags the stale reference."""
    (tmp_path / "gone.py").write_text("x", encoding="utf-8")
    _store(tmp_path, [_record("001", ["gone.py"])])
    (tmp_path / "gone.py").unlink()

    report = ledger_health(tmp_path)
    assert [d["id"] for d in report["stale"]] == ["001"]


def test_normalize_affected_files_keeps_missing_only_on_request(tmp_path):
    """The default rule (used when RECORDING) still drops non-existent paths;
    only the load path opts into preserving them."""
    from agent_core.decisions import normalize_affected_files

    (tmp_path / "gone.py").write_text("x", encoding="utf-8")
    (tmp_path / "gone.py").unlink()

    assert normalize_affected_files(tmp_path, ["gone.py"]) == []
    assert normalize_affected_files(tmp_path, ["gone.py"], keep_missing=True) == [
        "gone.py"
    ]


def test_escape_paths_still_dropped_when_keeping_missing(tmp_path):
    """``keep_missing`` must not resurrect paths outside the workspace."""
    from agent_core.decisions import normalize_affected_files

    out = normalize_affected_files(
        tmp_path, ["../outside.py", "gone.py"], keep_missing=True
    )
    assert out == ["gone.py"]


# ── revalidate_meta_warnings ───────────────────────────────────────────────


#: The shared negative-existence-claim warning text used by these cases.
_NEG_CLAIM_WARNING = (
    "Negative existence claim without a file reference — cannot be verified."
)


def _warned(decision_id: str, warnings: list[str], **extra) -> dict:
    rec = _record(decision_id, [])
    rec["meta_warnings"] = warnings
    rec.update(extra)
    return rec


def test_revalidate_clears_repeat_warning_when_token_is_grounded(tmp_path):
    """A token found in workspace source grounds the claim: cleared."""
    (tmp_path / "plan_proposed.md").write_text("x", encoding="utf-8")
    _store(
        tmp_path,
        [_warned("080", ["Repeats unverified claim reference: plan_proposed.md"])],
    )

    result = revalidate_meta_warnings(tmp_path)

    assert result["warnings_before"] == 1
    assert result["warnings_after"] == 0
    assert result["changes"][0]["cleared"] == [
        "Repeats unverified claim reference: plan_proposed.md"
    ]
    assert result["applied"] is False
    # read-only: the ledger still carries the warning
    stored = load_decisions(tmp_path)
    assert stored[0]["meta_warnings"] == [
        "Repeats unverified claim reference: plan_proposed.md"
    ]


def test_revalidate_keeps_repeat_warning_for_ungrounded_token(tmp_path):
    """A token that is nowhere in the workspace keeps its warning."""
    _store(tmp_path, [_warned("001", ["Repeats unverified claim reference: ghost.py"])])

    result = revalidate_meta_warnings(tmp_path)

    assert result["warnings_before"] == 1
    assert result["warnings_after"] == 1
    assert result["changes"] == []


def test_revalidate_grounds_stdlib_errno_constant(tmp_path):
    """``errno.EXDEV`` is a real POSIX constant, not an invented symbol."""
    _store(tmp_path, [_warned("106", ["Repeats unverified claim reference: EXDEV"])])

    result = revalidate_meta_warnings(tmp_path)

    assert [c["id"] for c in result["changes"]] == ["106"]


def test_revalidate_apply_drops_only_the_cleared_warning(tmp_path):
    """--apply keeps a warning that is still true (missing affected file)."""
    (tmp_path / "decisions.json").write_text("{}", encoding="utf-8")
    _store(
        tmp_path,
        [
            _warned(
                "084",
                [
                    "Affected file does not exist in workspace: .plans.json",
                    "Repeats unverified claim reference: decisions.json",
                ],
            )
        ],
    )

    result = revalidate_meta_warnings(tmp_path, apply=True)

    assert result["applied"] is True
    assert result["warnings_after"] == 1
    stored = load_decisions(tmp_path)
    assert stored[0]["meta_warnings"] == [
        "Affected file does not exist in workspace: .plans.json"
    ]


def test_revalidate_apply_removes_meta_warnings_key_when_all_clear(tmp_path):
    """An emptied list is dropped, so the record keeps its original shape."""
    (tmp_path / "decisions.json").write_text("{}", encoding="utf-8")
    _store(
        tmp_path,
        [_warned("083", ["Repeats unverified claim reference: decisions.json"])],
    )

    revalidate_meta_warnings(tmp_path, apply=True)

    stored = load_decisions(tmp_path)
    assert "meta_warnings" not in stored[0]
    assert stored[0]["affected_files"] == []


def test_revalidate_clears_negative_claim_once_text_is_verifiable(tmp_path):
    """A negative coverage claim only stands while the text still makes one."""
    _store(
        tmp_path,
        [
            _warned(
                "105",
                [_NEG_CLAIM_WARNING],
                context="no test-coverage thresholds were defined",
            ),
            _warned(
                "107",
                [_NEG_CLAIM_WARNING],
                context="no tests for this module",
            ),
        ],
    )

    result = revalidate_meta_warnings(tmp_path)

    # 105's text uses a hyphenated compound (not a claim); 107's is a real claim.
    cleared_ids = [c["id"] for c in result["changes"]]
    assert cleared_ids == ["105"]
    assert result["warnings_after"] == 1


def test_revalidate_keeps_unknown_warning_shape(tmp_path):
    """Only the four known shapes are re-checked; others are never dropped."""
    _store(tmp_path, [_warned("001", ["Some hand-written warning"])])

    result = revalidate_meta_warnings(tmp_path)

    assert result["changes"] == []
    assert result["warnings_after"] == 1

