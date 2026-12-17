"""Characterization tests for agent_core.decisions_index — index building,
cache invalidation and retrieval ranking."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_core import decisions_index as di
from agent_core.decisions import (
    STATUS_ACTIVE,
    STATUS_SUPERSEDED,
    add_decision,
)


@pytest.fixture()
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture(autouse=True)
def isolate_cache(tmp_path, monkeypatch):
    """Point CACHE_PATH at a temp file so tests never touch the real cache."""
    cache_file = tmp_path / "cache_index.json"
    monkeypatch.setattr(di, "CACHE_PATH", cache_file)
    return cache_file


def _touch(ws: Path, rel: str) -> None:
    (ws / rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / rel).write_text("", encoding="utf-8")


# ── _build_summary ───────────────────────────────────────────────────────────


class TestBuildSummary:
    def test_active_decision_uses_decision_field(self):
        d = {"status": STATUS_ACTIVE, "decision": "Use subprocess.", "title": "T"}
        assert di._build_summary(d) == "Use subprocess."

    def test_active_falls_back_to_title(self):
        d = {"status": STATUS_ACTIVE, "title": "Fallback title"}
        assert di._build_summary(d) == "Fallback title"

    def test_non_active_returns_empty(self):
        d = {"status": STATUS_SUPERSEDED, "decision": "Old.", "title": "T"}
        assert di._build_summary(d) == ""

    def test_long_text_truncated_with_ellipsis(self):
        long_text = "x" * 250
        d = {"status": STATUS_ACTIVE, "decision": long_text}
        result = di._build_summary(d)
        assert len(result) == 201  # 200 chars + ellipsis
        assert result.endswith("\u2026")

    def test_empty_decision_and_title_returns_empty(self):
        d = {"status": STATUS_ACTIVE}
        assert di._build_summary(d) == ""


# ── _relativize_path ─────────────────────────────────────────────────────────


class TestRelativizePath:
    def test_relative_path_resolved(self, workspace):
        result = di._relativize_path(workspace, "src/mod.py")
        assert result == "src/mod.py"

    def test_absolute_under_workspace(self, workspace):
        abs_path = str(workspace / "src" / "mod.py")
        result = di._relativize_path(workspace, abs_path)
        assert result == "src/mod.py"

    def test_outside_workspace_returns_none(self, workspace):
        result = di._relativize_path(workspace, "/etc/passwd")
        assert result is None

    def test_forward_slashes_normalized(self, workspace):
        # Backslash paths should still relativize correctly.
        result = di._relativize_path(workspace, "src\\mod.py")
        assert result == "src/mod.py"


# ── build_index ──────────────────────────────────────────────────────────────


class TestBuildIndex:
    def test_no_ledger_returns_empty_structure(self, workspace):
        index = di.build_index(str(workspace))
        assert index["version"] == di.INDEX_VERSION
        assert index["summaries"] == {}
        assert index["file_index"] == {}
        assert index["tag_index"] == {}

    def test_indexes_active_decisions(self, workspace):
        _touch(workspace, "agent.py")
        add_decision(
            str(workspace),
            "Use dataclasses",
            decision="Prefer dataclasses over dicts.",
            affected_files=["agent.py"],
            tags=["style"],
        )
        index = di.build_index(str(workspace))
        assert len(index["summaries"]) == 1
        assert "agent.py" in index["file_index"]
        assert "style" in index["tag_index"]

    def test_excludes_superseded(self, workspace):
        _touch(workspace, "old.py")
        add_decision(str(workspace), "Old decision", affected_files=["old.py"])
        # Mark as superseded by editing the ledger directly.
        ledger = workspace / ".decisions.json"
        data = json.loads(ledger.read_text(encoding="utf-8"))
        data[0]["status"] = STATUS_SUPERSEDED
        ledger.write_text(json.dumps(data), encoding="utf-8")

        index = di.build_index(str(workspace))
        assert index["summaries"] == {}

    def test_cache_file_written(self, workspace, isolate_cache):
        _touch(workspace, "x.py")
        add_decision(str(workspace), "Test", affected_files=["x.py"])
        di.build_index(str(workspace))
        assert isolate_cache.exists()
        cached = json.loads(isolate_cache.read_text(encoding="utf-8"))
        assert cached["version"] == di.INDEX_VERSION


# ── load_or_build_index ──────────────────────────────────────────────────────


class TestLoadOrBuildIndex:
    def test_rebuilds_when_no_cache(self, workspace):
        _touch(workspace, "a.py")
        add_decision(str(workspace), "A", affected_files=["a.py"])
        index = di.load_or_build_index(str(workspace))
        assert len(index["summaries"]) == 1

    def test_reuses_fresh_cache(self, workspace, isolate_cache):
        _touch(workspace, "b.py")
        add_decision(str(workspace), "B", affected_files=["b.py"])
        first = di.build_index(str(workspace))
        second = di.load_or_build_index(str(workspace))
        assert second["summaries"] == first["summaries"]

    def test_rebuilds_on_mtime_change(self, workspace, isolate_cache):
        _touch(workspace, "c.py")
        add_decision(str(workspace), "C", affected_files=["c.py"])
        di.build_index(str(workspace))
        # Touch the ledger to change mtime.
        ledger = workspace / ".decisions.json"
        os.utime(ledger, (0, 0))
        index = di.load_or_build_index(str(workspace))
        # Should have rebuilt (mtime mismatch).
        assert "built_at" in index

    def test_rebuilds_on_corrupt_cache(self, workspace, isolate_cache):
        _touch(workspace, "d.py")
        add_decision(str(workspace), "D", affected_files=["d.py"])
        isolate_cache.write_text("{corrupt", encoding="utf-8")
        index = di.load_or_build_index(str(workspace))
        assert len(index["summaries"]) == 1


# ── retrieve_decisions ───────────────────────────────────────────────────────


class TestRetrieveDecisions:
    def _make_index(self, workspace):
        _touch(workspace, "src/core.py")
        _touch(workspace, "src/util.py")
        add_decision(
            str(workspace),
            "Core constraint",
            decision="Never block the event loop.",
            affected_files=["src/core.py"],
            tags=["async"],
        )
        add_decision(
            str(workspace),
            "Util constraint",
            decision="Keep utils pure.",
            affected_files=["src/util.py"],
            tags=["style"],
        )
        return di.build_index(str(workspace))

    def test_file_match_returns_decision(self, workspace):
        index = self._make_index(workspace)
        results = di.retrieve_decisions(index, files=["src/core.py"])
        assert len(results) >= 1
        assert any(
            "core" in r["summary"].lower() or "event loop" in r["summary"].lower()
            for r in results
        )

    def test_tag_match_returns_decision(self, workspace):
        index = self._make_index(workspace)
        results = di.retrieve_decisions(index, tags=["style"])
        assert len(results) >= 1

    def test_no_match_returns_empty(self, workspace):
        index = self._make_index(workspace)
        results = di.retrieve_decisions(index, files=["nonexistent.py"], tags=[])
        assert results == []

    def test_top_k_limits_results(self, workspace):
        # Add many decisions for the same file.
        _touch(workspace, "many.py")
        for i in range(15):
            add_decision(str(workspace), f"D{i}", affected_files=["many.py"])
        index = di.build_index(str(workspace))
        results = di.retrieve_decisions(index, files=["many.py"], top_k=5)
        assert len(results) <= 5

    def test_basename_fallback(self, workspace):
        index = self._make_index(workspace)
        # Query with just the basename should still match via fallback.
        results = di.retrieve_decisions(index, files=["core.py"])
        assert len(results) >= 1

    def test_empty_files_and_tags_returns_empty(self, workspace):
        index = self._make_index(workspace)
        assert di.retrieve_decisions(index, files=[], tags=[]) == []
        assert di.retrieve_decisions(index) == []
