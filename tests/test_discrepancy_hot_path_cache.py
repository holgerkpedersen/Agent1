"""The per-tool-call discrepancy hook must not re-walk the filesystem.

``Agent._check_and_log_discrepancy`` runs on EVERY executed tool call, so the
cost of :func:`check_decision_compliance` is paid thousands of times per turn.
It used to resolve every path of every active decision
(``Path.resolve`` -> ``nt._getfinalpathname``) and re-mine each decision's
prose on each call: ~320 ms per call with 530 active decisions, i.e. the
dominant per-tool-call overhead of an agentic turn.

These tests pin the two caches that remove it, and — more importantly — that
the answers are unchanged.
"""

from __future__ import annotations

import json
import time

from agent_core.decisions import (
    _canonical_rel,
    clear_canonical_rel_cache,
    normalize_affected_files,
)
from agent_core.discrepancy import (
    GUARD_TAGS,
    _target_paths,
    check_decision_compliance,
    clear_decision_cache,
)


def _write_ledger(workspace, decisions: list[dict]) -> None:
    (workspace / ".decisions.json").write_text(
        json.dumps(decisions), encoding="utf-8"
    )


def _decision(
    decision_id: str, files: list[str], *, tags: list[str] | None = None
) -> dict:
    return {
        "id": decision_id,
        "title": f"decision {decision_id}",
        "context": "context",
        "decision": "decision text",
        "status": "active",
        "tags": tags or [],
        "affected_files": files,
    }


class TestCanonicalRelMemo:
    """``_canonical_rel`` answers the same, but resolves once per path."""

    def test_same_answer_warm_and_cold(self, tmp_path):
        clear_canonical_rel_cache()
        (tmp_path / "sub").mkdir()
        target = tmp_path / "sub" / "file.py"
        target.write_text("x", encoding="utf-8")

        cold = _canonical_rel(tmp_path, "sub/file.py")
        warm = _canonical_rel(tmp_path, "sub/file.py")

        assert cold == "sub/file.py"
        assert warm == cold

    def test_path_outside_workspace_is_still_none(self, tmp_path):
        clear_canonical_rel_cache()
        assert _canonical_rel(tmp_path, "../elsewhere/file.py") is None

    def test_missing_file_still_relative(self, tmp_path):
        """A path absent from disk keeps its lexical form (no existence check)."""
        clear_canonical_rel_cache()
        assert _canonical_rel(tmp_path, "gone/now.py") == "gone/now.py"

    def test_cache_clear_keeps_behaviour(self, tmp_path):
        clear_canonical_rel_cache()
        first = _canonical_rel(tmp_path, "a/b.py")
        clear_canonical_rel_cache()
        assert _canonical_rel(tmp_path, "a/b.py") == first

    def test_normalize_affected_files_unchanged(self, tmp_path):
        """The public normalizer relies on the memo and must keep its output."""
        clear_canonical_rel_cache()
        (tmp_path / "real.py").write_text("x", encoding="utf-8")
        got = normalize_affected_files(
            tmp_path, ["real.py", "../escape.py", "missing.py"]
        )
        assert got == ["real.py"]


class TestTargetPathsCache:
    """``_target_paths`` mining is cached per ledger state."""

    def test_guard_flag_and_paths_are_preserved(self, tmp_path):
        clear_decision_cache()
        (tmp_path / "agent_core" / "security").mkdir(parents=True)
        guard = _decision(
            "002", ["agent_core/security/"], tags=["self-modification-prevention"]
        )
        _write_ledger(tmp_path, [guard])

        targets = _target_paths(tmp_path, guard)

        assert targets.is_guard is True
        assert "agent_core/security" in targets.paths

    def test_guard_flag_comes_from_tags(self, tmp_path):
        clear_decision_cache()
        plain = _decision("003", ["agent_core/llm/tool_loop.py"])
        _write_ledger(tmp_path, [plain])

        assert _target_paths(tmp_path, plain).is_guard is False
        assert GUARD_TAGS  # the tag set the check reads

    def test_ledger_edit_invalidates_cached_targets(self, tmp_path):
        """A changed ledger must not serve a stale match surface."""
        clear_decision_cache()
        decision = _decision("004", ["one.py"])
        _write_ledger(tmp_path, [decision])
        before = _target_paths(tmp_path, decision)
        assert before.paths == ["one.py"]

        # Same id, wider path set, different file size -> new version key.
        _write_ledger(tmp_path, [_decision("004", ["one.py", "two.py"])])
        after = _target_paths(tmp_path, _decision("004", ["one.py", "two.py"]))

        assert after.paths == ["one.py", "two.py"]


class TestLedgerVersionInvalidation:
    """The target cache must never serve a stale match surface."""

    def test_new_guard_decision_is_seen_after_ledger_edit(self, tmp_path):
        clear_decision_cache()
        clear_canonical_rel_cache()
        args = {"path": "agent_core/security/x.py"}
        _write_ledger(tmp_path, [_decision("007", ["elsewhere/file.py"])])
        assert check_decision_compliance(tmp_path, "write", args, "ok", []) == []

        # Ledger gains a guard decision covering the written path.
        _write_ledger(
            tmp_path,
            [
                _decision("007", ["elsewhere/file.py"]),
                _decision(
                    "008",
                    ["agent_core/security/"],
                    tags=["self-modification-prevention"],
                ),
            ],
        )
        found = check_decision_compliance(tmp_path, "write", args, "ok", [])

        assert [d.decision_id for d in found] == ["008"]
        assert found[0].discrepancy_type == "contradiction"

    def test_removed_guard_decision_stops_firing(self, tmp_path):
        clear_decision_cache()
        args = {"path": "agent_core/security/x.py"}
        guard = _decision(
            "009", ["agent_core/security/"], tags=["self-modification-prevention"]
        )
        _write_ledger(tmp_path, [guard])
        assert check_decision_compliance(tmp_path, "write", args, "ok", [])

        # Same decision id, now marked resolved -> no longer active.
        resolved = dict(guard, status="superseded")
        _write_ledger(tmp_path, [resolved])

        assert check_decision_compliance(tmp_path, "write", args, "ok", []) == []


class TestComplianceSemanticsUnchanged:
    """Both caches must not change what the guard reports."""

    def test_guard_contradiction_still_detected(self, tmp_path):
        clear_decision_cache()
        clear_canonical_rel_cache()
        _write_ledger(
            tmp_path,
            [
                _decision(
                    "002",
                    ["agent_core/security/"],
                    tags=["self-modification-prevention"],
                )
            ],
        )

        found = check_decision_compliance(
            tmp_path, "write", {"path": "agent_core/security/x.py"}, "ok", []
        )

        assert len(found) == 1
        assert found[0].decision_id == "002"
        assert found[0].discrepancy_type == "contradiction"
        assert found[0].severity == "critical"

    def test_refused_guard_call_is_blocked_action(self, tmp_path):
        clear_decision_cache()
        _write_ledger(
            tmp_path,
            [
                _decision(
                    "002",
                    ["agent_core/security/"],
                    tags=["self-modification-prevention"],
                )
            ],
        )

        found = check_decision_compliance(
            tmp_path,
            "write",
            {"path": "agent_core/security/x.py"},
            "Refused: blocked by guard",
            [],
        )

        assert [d.discrepancy_type for d in found] == ["blocked_action"]

    def test_read_of_guarded_tree_is_allowed(self, tmp_path):
        clear_decision_cache()
        _write_ledger(
            tmp_path,
            [
                _decision(
                    "002",
                    ["agent_core/security/"],
                    tags=["self-modification-prevention"],
                )
            ],
        )

        assert (
            check_decision_compliance(
                tmp_path, "read", {"path": "agent_core/security/x.py"}, "ok", []
            )
            == []
        )

    def test_repeated_calls_stay_consistent(self, tmp_path):
        clear_decision_cache()
        clear_canonical_rel_cache()
        _write_ledger(tmp_path, [_decision("005", ["agent_core/llm/tool_loop.py"])])
        args = {"path": "agent_core/llm/tool_loop.py"}

        results = [
            check_decision_compliance(tmp_path, "write", args, "ok", [])
            for _ in range(5)
        ]

        assert [len(r) for r in results] == [len(results[0])] * 5


class TestHotPathIsFast:
    """A warm compliance check must stay far below the old ~320 ms."""

    def test_warm_check_is_sub_25ms(self, tmp_path):
        clear_decision_cache()
        clear_canonical_rel_cache()
        decision = _decision("006", ["agent_core/llm/tool_loop.py"])
        _write_ledger(tmp_path, [decision])
        args = {"path": "agent_core/llm/tool_loop.py"}
        # Warm both caches (cold path may touch the filesystem once).
        check_decision_compliance(tmp_path, "read", args, "ok", [])

        start = time.perf_counter()
        for _ in range(20):
            check_decision_compliance(tmp_path, "read", args, "ok", [])
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert elapsed_ms / 20 < 25, (
            f"warm compliance check took {elapsed_ms / 20:.1f} ms per call; "
            "the per-decision path resolution is uncached again"
        )
