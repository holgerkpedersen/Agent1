"""Tests for agent_core.decisions_index — RAG-style decision retrieval.

Targets a 252-line module with ~8.7% coverage. Tests the pure-logic functions:
_build_summary, _relativize_path, build_index, load_or_build_index,
retrieve_decisions, _load_title_by_id.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch, MagicMock


from agent_core.decisions_index import (
    _build_summary,
    _relativize_path,
    build_index,
    load_or_build_index,
    retrieve_decisions,
    _load_title_by_id,
    INDEX_VERSION,
)


# ── _build_summary ─────────────────────────────────────────────────────────────


class TestBuildSummary:
    def test_active_decision_with_decision_field(self):
        decision = {
            "status": "active",
            "decision": "Use SOLID principles in all code",
        }
        result = _build_summary(decision)
        assert result == "Use SOLID principles in all code"

    def test_active_decision_fallback_to_title(self):
        decision = {
            "status": "active",
            "title": "Prefer composition over inheritance",
        }
        result = _build_summary(decision)
        assert result == "Prefer composition over inheritance"

    def test_non_active_returns_empty(self):
        decision = {
            "status": "superseded",
            "decision": "Old rule",
        }
        result = _build_summary(decision)
        assert result == ""

    def test_truncates_long_text(self):
        long_text = "x" * 300
        decision = {
            "status": "active",
            "decision": long_text,
        }
        result = _build_summary(decision)
        assert len(result) <= 201  # 200 chars + ellipsis
        assert result.endswith("\u2026")

    def test_empty_decision_and_title(self):
        decision = {"status": "active"}
        result = _build_summary(decision)
        assert result == ""


# ── _relativize_path ───────────────────────────────────────────────────────────


class TestRelativizePath:
    def test_relative_path_under_workspace(self, tmp_path):
        workspace = tmp_path
        result = _relativize_path(workspace, "src/module.py")
        assert result == "src/module.py"

    def test_absolute_path_under_workspace(self, tmp_path):
        workspace = tmp_path.resolve()
        abs_path = workspace / "agent.py"
        result = _relativize_path(workspace, str(abs_path))
        assert result == "agent.py"

    def test_path_outside_workspace_returns_none(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        outside = tmp_path / "outside.py"
        result = _relativize_path(workspace, str(outside))
        assert result is None

    def test_forward_slash_normalization(self, tmp_path):
        workspace = tmp_path
        result = _relativize_path(workspace, "src\\module.py")
        # Should normalize backslashes to forward slashes
        assert "/" in result or "\\" not in result


# ── build_index ────────────────────────────────────────────────────────────────


class TestBuildIndex:
    def test_no_ledger_file(self, tmp_path):
        index = build_index(tmp_path)
        assert index["version"] == INDEX_VERSION
        assert index["summaries"] == {}
        assert index["file_index"] == {}
        assert index["tag_index"] == {}

    @patch("agent_core.decisions_index.load_decisions")
    def test_with_active_decisions(self, mock_load, tmp_path):
        # Create a fake ledger file so mtime check works
        ledger = tmp_path / ".decisions.json"
        ledger.write_text("[]", encoding="utf-8")

        mock_load.return_value = [
            {
                "id": "d1",
                "status": "active",
                "decision": "Use pytest for testing",
                "affected_files": ["tests/test_agent.py"],
                "tags": ["testing", "pytest"],
            },
            {
                "id": "d2",
                "status": "superseded",
                "decision": "Old rule (should be excluded)",
                "affected_files": ["old.py"],
                "tags": ["deprecated"],
            },
        ]

        with patch("agent_core.decisions_index.CACHE_PATH") as mock_cache:
            mock_cache.parent.mkdir = MagicMock()
            mock_cache.write_text = MagicMock()

            index = build_index(tmp_path)

        assert "d1" in index["summaries"]
        assert "d2" not in index["summaries"]
        assert "tests/test_agent.py" in index["file_index"]
        assert "testing" in index["tag_index"]


# ── load_or_build_index ────────────────────────────────────────────────────────


class TestLoadOrBuildIndex:
    def test_cache_miss_rebuilds(self, tmp_path):
        with patch("agent_core.decisions_index.CACHE_PATH") as mock_cache:
            mock_cache.read_text.side_effect = FileNotFoundError()
            mock_cache.parent.mkdir = MagicMock()
            mock_cache.write_text = MagicMock()

            with patch("agent_core.decisions_index.build_index") as mock_build:
                mock_build.return_value = {"version": INDEX_VERSION}
                load_or_build_index(tmp_path)
                mock_build.assert_called_once()

    def test_version_mismatch_rebuilds(self, tmp_path):
        ledger = tmp_path / ".decisions.json"
        ledger.write_text("[]", encoding="utf-8")

        with patch("agent_core.decisions_index.CACHE_PATH") as mock_cache:
            mock_cache.read_text.return_value = json.dumps({
                "version": INDEX_VERSION - 1,  # old version
                "ledger_mtime": os.path.getmtime(ledger),
            })
            mock_cache.parent.mkdir = MagicMock()
            mock_cache.write_text = MagicMock()

            with patch("agent_core.decisions_index.build_index") as mock_build:
                mock_build.return_value = {"version": INDEX_VERSION}
                load_or_build_index(tmp_path)
                mock_build.assert_called_once()

    def test_corrupt_cache_rebuilds(self, tmp_path):
        ledger = tmp_path / ".decisions.json"
        ledger.write_text("[]", encoding="utf-8")

        with patch("agent_core.decisions_index.CACHE_PATH") as mock_cache:
            mock_cache.read_text.return_value = "not valid json {{{"
            mock_cache.parent.mkdir = MagicMock()
            mock_cache.write_text = MagicMock()

            with patch("agent_core.decisions_index.build_index") as mock_build:
                mock_build.return_value = {"version": INDEX_VERSION}
                load_or_build_index(tmp_path)
                mock_build.assert_called_once()


# ── retrieve_decisions ─────────────────────────────────────────────────────────


class TestRetrieveDecisions:
    def test_empty_index(self):
        index = {
            "summaries": {},
            "file_index": {},
            "tag_index": {},
        }
        result = retrieve_decisions(index, files=["test.py"])
        assert result == []

    def test_file_match_exact(self):
        index = {
            "summaries": {"d1": "Use pytest"},
            "file_index": {"tests/test_agent.py": ["d1"]},
            "tag_index": {},
        }
        with patch("agent_core.decisions_index._load_title_by_id") as mock_title:
            mock_title.return_value = "Testing Decision"
            result = retrieve_decisions(index, files=["tests/test_agent.py"])

        assert len(result) == 1
        assert result[0]["id"] == "d1"
        assert result[0]["summary"] == "Use pytest"

    def test_file_match_basename_fallback(self):
        index = {
            "summaries": {"d1": "Refactor agent.py"},
            "file_index": {"agent.py": ["d1"]},
            "tag_index": {},
        }
        with patch("agent_core.decisions_index._load_title_by_id") as mock_title:
            mock_title.return_value = "Agent Refactoring"
            result = retrieve_decisions(index, files=["src/agent.py"])

        # Basename match should give weight 1 (not exact match weight 2)
        assert len(result) == 1

    def test_tag_match(self):
        index = {
            "summaries": {"d1": "Use type hints"},
            "file_index": {},
            "tag_index": {"typing": ["d1"]},
        }
        with patch("agent_core.decisions_index._load_title_by_id") as mock_title:
            mock_title.return_value = "Type Hints"
            result = retrieve_decisions(index, tags=["typing"])

        assert len(result) == 1
        assert result[0]["id"] == "d1"

    def test_combined_file_and_tag_ranking(self):
        index = {
            "summaries": {"d1": "File match", "d2": "Tag match"},
            "file_index": {"agent.py": ["d1"]},
            "tag_index": {"python": ["d2"]},
        }
        with patch("agent_core.decisions_index._load_title_by_id") as mock_title:
            mock_title.return_value = "Decision"
            result = retrieve_decisions(
                index, files=["agent.py"], tags=["python"]
            )

        # d1 should rank higher (file match weight 2 > tag match weight 1)
        assert len(result) == 2
        assert result[0]["id"] == "d1"
        assert result[1]["id"] == "d2"

    def test_top_k_limit(self):
        index = {
            "summaries": {f"d{i}": f"Decision {i}" for i in range(20)},
            "file_index": {"test.py": [f"d{i}" for i in range(20)]},
            "tag_index": {},
        }
        with patch("agent_core.decisions_index._load_title_by_id") as mock_title:
            mock_title.return_value = "Decision"
            result = retrieve_decisions(index, files=["test.py"], top_k=5)

        assert len(result) == 5

    def test_no_files_or_tags_returns_empty(self):
        index = {
            "summaries": {"d1": "Some decision"},
            "file_index": {},
            "tag_index": {},
        }
        result = retrieve_decisions(index)
        assert result == []


# ── _load_title_by_id ──────────────────────────────────────────────────────────


class TestLoadTitleById:
    @patch("agent_core.decisions_index.load_decisions")
    def test_finds_title(self, mock_load):
        mock_load.return_value = [
            {"id": "d1", "title": "First Decision"},
            {"id": "d2", "title": "Second Decision"},
        ]
        result = _load_title_by_id("d2")
        assert result == "Second Decision"

    @patch("agent_core.decisions_index.load_decisions")
    def test_not_found_returns_empty(self, mock_load):
        mock_load.return_value = [{"id": "d1", "title": "Only One"}]
        result = _load_title_by_id("nonexistent")
        assert result == ""

    @patch("agent_core.decisions_index.load_decisions")
    def test_exception_returns_empty(self, mock_load):
        mock_load.side_effect = Exception("Load failed")
        result = _load_title_by_id("d1")
        assert result == ""
