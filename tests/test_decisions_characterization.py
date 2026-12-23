"""Characterization tests for agent_core.decisions.

Covers the decision ledger: CRUD, search, graph, health, autonomous
decisions, discrepancies, and prompt rendering.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core.decisions import (
    AUTONOMOUS_CATEGORY,
    AUTONOMOUS_TAG,
    CATEGORIES,
    DISCREPANCIES_FILE,
    DISCREPANCIES_MAX_LINES,
    SOURCE_AUTONOMOUS,
    STATUS_ACTIVE,
    STATUS_ARCHIVED,
    STATUS_SUPERSEDED,
    STATUS_VOID,
    add_decision,
    annotate_candidates,
    build_category_index,
    build_decision_graph,
    clear_contradiction_cache,
    count_by_category,
    count_by_status,
    detect_autonomous_decisions,
    find_decisions,
    find_meta_warnings,
    find_open_contradictions,
    find_overlaps,
    find_stale_decisions,
    format_for_prompt,
    is_autonomous_decision,
    ledger_health,
    load_decisions,
    load_discrepancies,
    looks_like_path,
    normalize_affected_files,
    record_autonomous_decision,
    record_autonomous_decisions,
    record_discrepancy,
    save_decisions,
    workspace_paths,
)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def populated_ws(ws: Path) -> Path:
    """Workspace with a few decisions and files on disk."""
    (ws / "agent_core").mkdir()
    (ws / "agent_core" / "decisions.py").write_text("# module\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_decisions.py").write_text("# test\n", encoding="utf-8")
    add_decision(
        ws,
        title="Use SQLite for storage",
        decision="SQLite over Postgres",
        rationale="simplicity",
        affected_files=["agent_core/decisions.py"],
        tags=["architecture"],
    )
    add_decision(
        ws,
        title="Add retry logic",
        decision="Retry 3 times",
        rationale="flaky network",
        tags=["reliability"],
    )
    return ws


class TestConstants:
    def test_statuses(self):
        assert STATUS_ACTIVE == "active"
        assert STATUS_SUPERSEDED == "superseded"
        assert STATUS_ARCHIVED == "archived"
        assert STATUS_VOID == "void"

    def test_categories_contains_expected(self):
        assert "security" in CATEGORIES
        assert "architecture" in CATEGORIES
        assert "autonomous" in CATEGORIES
        assert len(CATEGORIES) >= 10

    def test_file_constants(self):
        assert DISCREPANCIES_FILE == ".discrepancies.jsonl"
        assert DISCREPANCIES_MAX_LINES == 2000
        assert SOURCE_AUTONOMOUS == "agent"


class TestNormalizeAffectedFiles:
    def test_empty_list(self, ws: Path):
        assert normalize_affected_files(ws, []) == []

    def test_none_returns_empty(self, ws: Path):
        assert normalize_affected_files(ws, None) == []

    def test_relative_path_resolved(self, ws: Path):
        (ws / "src").mkdir()
        (ws / "src" / "mod.py").write_text("x", encoding="utf-8")
        result = normalize_affected_files(ws, ["src/mod.py"])
        assert result == ["src/mod.py"]

    def test_absolute_path_under_workspace(self, ws: Path):
        (ws / "file.txt").write_text("data", encoding="utf-8")
        abs_path = str(ws / "file.txt")
        result = normalize_affected_files(ws, [abs_path])
        assert result == ["file.txt"]

    def test_outside_workspace_dropped(self, ws: Path):
        result = normalize_affected_files(ws, ["../outside/file.py"])
        assert result == []

    def test_nonexistent_file_dropped(self, ws: Path):
        result = normalize_affected_files(ws, ["nonexistent/file.py"])
        assert result == []

    def test_backslash_normalized(self, ws: Path):
        (ws / "dir").mkdir()
        (ws / "dir" / "file.txt").write_text("x", encoding="utf-8")
        result = normalize_affected_files(ws, ["dir\\file.txt"])
        assert result == ["dir/file.txt"]

    def test_duplicates_removed(self, ws: Path):
        (ws / "a.py").write_text("x", encoding="utf-8")
        result = normalize_affected_files(ws, ["a.py", "a.py"])
        assert result == ["a.py"]


class TestLoadSaveDecisions:
    def test_load_empty_workspace(self, ws: Path):
        assert load_decisions(ws) == []

    def test_save_and_load_roundtrip(self, ws: Path):
        decisions = [
            {
                "id": "001",
                "title": "Test decision",
                "status": "active",
                "tags": ["test"],
                "affected_files": [],
                "date": "2024-01-01T00:00:00+00:00",
            },
        ]
        save_decisions(ws, decisions)
        loaded = load_decisions(ws)
        assert len(loaded) == 1
        assert loaded[0]["title"] == "Test decision"

    def test_load_normalizes_legacy_records(self, ws: Path):
        legacy = [
            {
                "id": "001",
                "title": "Legacy",
                "tags": None,
                "created_at": "2024-01-01T00:00:00+00:00",
                "status": "unknown_status",
            },
        ]
        (ws / ".decisions.json").write_text(json.dumps(legacy), encoding="utf-8")
        loaded = load_decisions(ws)
        assert loaded[0]["tags"] == []
        assert loaded[0]["date"] == "2024-01-01T00:00:00+00:00"
        assert loaded[0]["status"] == STATUS_ACTIVE

    def test_load_corrupt_json_returns_empty(self, ws: Path):
        (ws / ".decisions.json").write_text("{invalid json", encoding="utf-8")
        assert load_decisions(ws) == []

    def test_load_non_list_json_returns_empty(self, ws: Path):
        (ws / ".decisions.json").write_text('{"not": "a list"}', encoding="utf-8")
        assert load_decisions(ws) == []


class TestAddDecision:
    def test_add_decision_creates_record(self, ws: Path):
        record = add_decision(
            ws,
            title="New decision",
            context="ctx",
            decision="decided",
            rationale="because",
        )
        assert record["id"] == "001"
        assert record["title"] == "New decision"
        assert record["status"] == STATUS_ACTIVE
        assert record["contradictions"] == []

    def test_add_decision_increments_id(self, ws: Path):
        add_decision(ws, title="First")
        second = add_decision(ws, title="Second")
        assert second["id"] == "002"

    def test_add_decision_with_affected_files(self, populated_ws: Path):
        record = add_decision(
            populated_ws, title="New", affected_files=["agent_core/decisions.py"]
        )
        assert "agent_core/decisions.py" in record["affected_files"]

    def test_add_decision_with_tags(self, ws: Path):
        record = add_decision(ws, title="Tagged", tags=["security", "critical"])
        assert "security" in record["tags"]
        assert "critical" in record["tags"]

    def test_add_decision_with_warnings(self, ws: Path):
        record = add_decision(ws, title="Warned", warnings=["unverified claim"])
        assert record["meta_warnings"] == ["unverified claim"]

    def test_add_decision_with_source(self, ws: Path):
        record = add_decision(ws, title="From agent", source=SOURCE_AUTONOMOUS)
        assert record["source"] == SOURCE_AUTONOMOUS

    def test_add_decision_empty_source_not_stored(self, ws: Path):
        record = add_decision(ws, title="Manual")
        assert "source" not in record


class TestFindDecisions:
    def test_find_all(self, populated_ws: Path):
        results = find_decisions(populated_ws)
        assert len(results) == 2

    def test_find_by_tag(self, populated_ws: Path):
        results = find_decisions(populated_ws, tags=["architecture"])
        assert len(results) == 1
        assert results[0]["title"] == "Use SQLite for storage"

    def test_find_by_keyword(self, populated_ws: Path):
        results = find_decisions(populated_ws, keyword="retry")
        assert len(results) == 1
        assert (
            "retry" in results[0]["title"].lower()
            or "retry" in results[0]["decision"].lower()
        )

    def test_find_by_status(self, populated_ws: Path):
        results = find_decisions(populated_ws, status=STATUS_ACTIVE)
        assert len(results) == 2

    def test_find_by_category(self, ws: Path):
        add_decision(ws, title="Sec", category="security")
        add_decision(ws, title="Arch", category="architecture")
        results = find_decisions(ws, category="security")
        assert len(results) == 1
        assert results[0]["title"] == "Sec"

    def test_find_by_files(self, populated_ws: Path):
        results = find_decisions(populated_ws, files=["agent_core/decisions.py"])
        assert len(results) == 1


class TestCountByStatus:
    def test_count_all_active(self, populated_ws: Path):
        decisions = load_decisions(populated_ws)
        counts = count_by_status(decisions)
        assert counts[STATUS_ACTIVE] == 2

    def test_count_mixed_statuses(self, ws: Path):
        add_decision(ws, title="A")
        add_decision(ws, title="B")
        decisions = load_decisions(ws)
        decisions[0]["status"] = STATUS_SUPERSEDED
        counts = count_by_status(decisions)
        assert counts[STATUS_ACTIVE] == 1
        assert counts[STATUS_SUPERSEDED] == 1


class TestCountByCategory:
    def test_count_empty(self):
        assert count_by_category([]) == {}

    def test_count_with_categories(self, ws: Path):
        add_decision(ws, title="A", category="security")
        add_decision(ws, title="B", category="security")
        add_decision(ws, title="C", category="architecture")
        decisions = load_decisions(ws)
        counts = count_by_category(decisions)
        assert counts["security"] == 2
        assert counts["architecture"] == 1

    def test_uncategorized_last(self, ws: Path):
        add_decision(ws, title="A", category="")
        decisions = load_decisions(ws)
        counts = count_by_category(decisions)
        assert "(uncategorized)" in counts


class TestFindOverlaps:
    def test_no_overlap(self, ws: Path):
        new = {"tags": ["new"], "affected_files": []}
        existing = [{"tags": ["old"], "affected_files": [], "id": "001"}]
        overlaps = find_overlaps(new, existing, ws)
        assert len(overlaps) == 0

    def test_overlap_by_tag(self, ws: Path):
        new = {"tags": ["security"], "affected_files": []}
        existing = [
            {"tags": ["security", "critical"], "affected_files": [], "id": "001"}
        ]
        overlaps = find_overlaps(new, existing, ws)
        assert len(overlaps) == 1

    def test_overlap_by_file(self, populated_ws: Path):
        new = {"tags": [], "affected_files": ["agent_core/decisions.py"]}
        existing = load_decisions(populated_ws)
        overlaps = find_overlaps(new, existing, populated_ws)
        assert len(overlaps) >= 1


class TestBuildDecisionGraph:
    def test_empty_graph(self):
        graph = build_decision_graph([])
        assert graph["decisions"] == {}
        assert graph["files"] == {}
        assert graph["tags"] == {}

    def test_graph_with_decisions(self, ws: Path):
        (ws / "a.py").write_text("x", encoding="utf-8")
        add_decision(ws, title="A", affected_files=["a.py"], tags=["tag1"])
        decisions = load_decisions(ws)
        graph = build_decision_graph(decisions)
        assert "001" in graph["decisions"]
        assert "a.py" in graph["files"]
        assert "tag1" in graph["tags"]


class TestBuildCategoryIndex:
    def test_empty_index(self):
        assert build_category_index([]) == {}

    def test_index_with_categories(self, ws: Path):
        add_decision(ws, title="A", category="security")
        add_decision(ws, title="B", category="architecture")
        decisions = load_decisions(ws)
        index = build_category_index(decisions)
        assert "security" in index
        assert "001" in index["security"]


class TestFormatForPrompt:
    def test_empty_returns_empty_string(self):
        assert format_for_prompt([]) == ""

    def test_format_with_decisions(self, ws: Path):
        add_decision(ws, title="Test", decision="Use X", rationale="because Y")
        decisions = load_decisions(ws)
        prompt = format_for_prompt(decisions)
        assert "Past Decisions" in prompt
        assert "Use X" in prompt


class TestFindStaleDecisions:
    def test_no_stale_when_files_exist(self, populated_ws: Path):
        decisions = load_decisions(populated_ws)
        stale = find_stale_decisions(populated_ws, decisions)
        assert len(stale) == 0

    def test_detects_missing_file(self, ws: Path):
        (ws / "deleted.py").write_text("temp", encoding="utf-8")
        add_decision(ws, title="Gone", affected_files=["deleted.py"])
        decisions = load_decisions(ws)
        assert len(decisions[0]["affected_files"]) == 1
        (ws / "deleted.py").unlink()
        stale = find_stale_decisions(ws, decisions)
        assert len(stale) == 1
        assert "_missing_files" in stale[0]

    def test_skips_non_active_status(self, ws: Path):
        add_decision(ws, title="Old", affected_files=["old.py"])
        decisions = load_decisions(ws)
        decisions[0]["status"] = STATUS_SUPERSEDED
        stale = find_stale_decisions(ws, decisions)
        assert len(stale) == 0


class TestFindOpenContradictions:
    def test_no_contradictions(self, populated_ws: Path):
        decisions = load_decisions(populated_ws)
        open_list = find_open_contradictions(decisions)
        assert len(open_list) == 0

    def test_detects_open_contradiction(self, ws: Path):
        add_decision(ws, title="A")
        decisions = load_decisions(ws)
        decisions[0]["contradictions"] = [{"id": "c1", "status": "open"}]
        open_list = find_open_contradictions(decisions)
        assert len(open_list) == 1
        assert "_open_contradiction_ids" in open_list[0]

    def test_ignores_resolved_contradictions(self, ws: Path):
        add_decision(ws, title="A")
        decisions = load_decisions(ws)
        decisions[0]["contradictions"] = [{"id": "c1", "status": "resolved"}]
        open_list = find_open_contradictions(decisions)
        assert len(open_list) == 0


class TestFindMetaWarnings:
    def test_no_warnings(self, populated_ws: Path):
        decisions = load_decisions(populated_ws)
        flagged = find_meta_warnings(decisions)
        assert len(flagged) == 0

    def test_detects_warnings(self, ws: Path):
        add_decision(ws, title="Warned", warnings=["unverified"])
        decisions = load_decisions(ws)
        flagged = find_meta_warnings(decisions)
        assert len(flagged) == 1
        assert "_meta_warnings" in flagged[0]


class TestLedgerHealth:
    def test_health_report_structure(self, populated_ws: Path):
        health = ledger_health(populated_ws)
        assert "stale" in health
        assert "open_contradictions" in health
        assert "meta_warnings" in health

    def test_health_with_explicit_decisions(self, ws: Path):
        add_decision(ws, title="A")
        decisions = load_decisions(ws)
        health = ledger_health(ws, decisions)
        assert isinstance(health, dict)


class TestIsAutonomousDecision:
    def test_by_source(self):
        record = {"source": SOURCE_AUTONOMOUS}
        assert is_autonomous_decision(record) is True

    def test_by_tag(self):
        record = {"tags": [AUTONOMOUS_TAG]}
        assert is_autonomous_decision(record) is True

    def test_not_autonomous(self):
        record = {"source": "human", "tags": ["manual"]}
        assert is_autonomous_decision(record) is False


class TestRecordAutonomousDecision:
    def test_creates_record_with_category_and_tag(self, ws: Path):
        record = record_autonomous_decision(ws, title="Auto decision", context="ctx")
        assert record["category"] == AUTONOMOUS_CATEGORY
        assert AUTONOMOUS_TAG in record["tags"]
        assert record["source"] == SOURCE_AUTONOMOUS

    def test_requires_title(self, ws: Path):
        with pytest.raises(ValueError, match="needs a title"):
            record_autonomous_decision(ws, title="")

    def test_normalizes_tags(self, ws: Path):
        record = record_autonomous_decision(
            ws, title="Tagged", tags=["Security", "security"]
        )
        assert record["tags"].count("security") == 1


class TestRecordAutonomousDecisions:
    def test_empty_candidates_returns_empty(self, ws: Path):
        result = record_autonomous_decisions(ws, [])
        assert result == []

    def test_promotes_new_candidate(self, ws: Path):
        candidates = [
            {
                "title": "New auto",
                "context": "ctx",
                "decision": "decided",
                "rationale": "why",
                "affected_files": [],
                "tags": ["auto"],
            },
        ]
        stored = record_autonomous_decisions(ws, candidates)
        assert len(stored) == 1
        assert stored[0]["title"] == "New auto"

    def test_does_not_duplicate_existing_title(self, ws: Path):
        add_decision(ws, title="Existing")
        candidates = [
            {
                "title": "Existing",
                "context": "",
                "decision": "",
                "rationale": "",
                "affected_files": [],
                "tags": [],
            }
        ]
        stored = record_autonomous_decisions(ws, candidates)
        assert len(stored) == 0


class TestLooksLikePath:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("agent_core/decisions.py", True),
            (".decisions.json", True),
            ("tests/test_decisions.py", True),
            ("README.md", True),
            ("once", False),
            ("cards", False),
            ("done", False),
            ("(idempotent),", False),
            ("echo done", False),
            ("git status", False),
            ("src/mod.py:42", False),
        ],
    )
    def test_path_detection(self, value: str, expected: bool):
        assert looks_like_path(value) is expected

    def test_empty_string(self):
        assert looks_like_path("") is False

    def test_none_converted_to_string(self):
        assert looks_like_path(None) is False


class TestWorkspacePaths:
    def test_single_string(self, ws: Path):
        (ws / "file.py").write_text("x", encoding="utf-8")
        result = workspace_paths(ws, "file.py")
        assert result == ["file.py"]

    def test_list_of_strings(self, ws: Path):
        (ws / "a.py").write_text("x", encoding="utf-8")
        (ws / "b.py").write_text("y", encoding="utf-8")
        result = workspace_paths(ws, ["a.py", "b.py"])
        assert len(result) == 2

    def test_non_string_skipped(self, ws: Path):
        result = workspace_paths(ws, [123, None, {"key": "value"}])
        assert result == []

    def test_outside_workspace_dropped(self, ws: Path):
        result = workspace_paths(ws, ["../outside.py"])
        assert result == []


class TestDetectAutonomousDecisions:
    def test_write_tool_detected(self, ws: Path):
        (ws / "target.py").write_text("x", encoding="utf-8")
        candidates = detect_autonomous_decisions(
            ws, "write", {"path": "target.py"}, "File written successfully"
        )
        assert len(candidates) >= 1
        assert any("target.py" in c["affected_files"] for c in candidates)

    def test_read_tool_not_detected(self, ws: Path):
        candidates = detect_autonomous_decisions(
            ws, "read", {"path": "file.py"}, "File contents..."
        )
        assert len(candidates) == 0

    def test_plan_mode_rejection_skipped(self, ws: Path):
        candidates = detect_autonomous_decisions(
            ws, "write", {"path": "x.py"}, "[plan mode] Blocked"
        )
        assert len(candidates) == 0

    def test_failed_call_skipped(self, ws: Path):
        candidates = detect_autonomous_decisions(
            ws, "write", {"path": "x.py"}, "Error: permission denied"
        )
        assert len(candidates) == 0

    def test_git_commit_detected(self, ws: Path):
        candidates = detect_autonomous_decisions(
            ws, "git", {"subcommand": "commit"}, "Committed successfully"
        )
        assert len(candidates) >= 1
        assert any("git commit" in c["title"].lower() for c in candidates)

    def test_delegation_detected(self, ws: Path):
        candidates = detect_autonomous_decisions(
            ws, "delegate", {"role": "researcher"}, "Task delegated"
        )
        assert len(candidates) >= 1
        assert any("delegat" in c["title"].lower() for c in candidates)

    def test_user_named_path_skipped(self, ws: Path):
        (ws / "user_file.py").write_text("x", encoding="utf-8")
        candidates = detect_autonomous_decisions(
            ws,
            "write",
            {"path": "user_file.py"},
            "Written",
            user_input="edit user_file.py",
        )
        assert len(candidates) == 0


class TestRecordDiscrepancy:
    def test_creates_file(self, ws: Path):
        record_discrepancy(ws, {"type": "test", "severity": "info"})
        assert (ws / DISCREPANCIES_FILE).exists()

    def test_appends_multiple_records(self, ws: Path):
        record_discrepancy(ws, {"id": 1})
        record_discrepancy(ws, {"id": 2})
        lines = (
            (ws / DISCREPANCIES_FILE).read_text(encoding="utf-8").strip().splitlines()
        )
        assert len(lines) == 2

    def test_stamps_detected_at(self, ws: Path):
        record_discrepancy(ws, {"type": "test"})
        records = load_discrepancies(ws)
        assert "detected_at" in records[0]


class TestLoadDiscrepancies:
    def test_empty_when_no_file(self, ws: Path):
        assert load_discrepancies(ws) == []

    def test_loads_records(self, ws: Path):
        record_discrepancy(ws, {"id": 1, "severity": "high"})
        record_discrepancy(ws, {"id": 2, "severity": "low"})
        records = load_discrepancies(ws)
        assert len(records) == 2

    def test_filter_by_severity(self, ws: Path):
        record_discrepancy(ws, {"id": 1, "severity": "high"})
        record_discrepancy(ws, {"id": 2, "severity": "low"})
        records = load_discrepancies(ws, severity="high")
        assert len(records) == 1

    def test_skips_invalid_lines(self, ws: Path):
        (ws / DISCREPANCIES_FILE).write_text(
            '{"valid": true}\ninvalid json\n', encoding="utf-8"
        )
        records = load_discrepancies(ws)
        assert len(records) == 1


class TestAnnotateCandidates:
    def test_no_warnings_for_clean_candidate(self, ws: Path):
        (ws / "exists.py").write_text("x", encoding="utf-8")
        candidates = [{"title": "Clean", "affected_files": ["exists.py"]}]
        result = annotate_candidates(candidates, ws)
        assert "warnings" not in result[0]

    def test_detects_missing_file(self, ws: Path):
        candidates = [{"title": "Missing", "affected_files": ["nonexistent.py"]}]
        result = annotate_candidates(candidates, ws)
        assert "warnings" in result[0]
        assert any("does not exist" in w for w in result[0]["warnings"])

    def test_detects_negative_claim_without_ref(self, ws: Path):
        candidates = [{"title": "No tests", "context": "no tests for this module"}]
        result = annotate_candidates(candidates, ws)
        assert "warnings" in result[0]


class TestClearContradictionCache:
    def test_cache_cleared(self):
        clear_contradiction_cache()
        # Should not raise; just verifies the function exists and runs.


class TestDecisionCache:
    def test_lazy_loading(self, ws: Path):
        from agent_core.decisions import DecisionCache

        cache = DecisionCache(ws)
        decisions = cache.get_decisions()
        assert decisions == []

    def test_caches_graph(self, populated_ws: Path):
        from agent_core.decisions import DecisionCache

        cache = DecisionCache(populated_ws)
        graph1 = cache.get_graph()
        graph2 = cache.get_graph()
        assert graph1 is graph2  # Same object (cached)

    def test_caches_category_index(self, populated_ws: Path):
        from agent_core.decisions import DecisionCache

        cache = DecisionCache(populated_ws)
        idx1 = cache.get_category_index()
        idx2 = cache.get_category_index()
        assert idx1 is idx2  # Same object (cached)

    def test_category_index_maps_categories_to_decision_ids(self, populated_ws: Path):
        from agent_core.decisions import DecisionCache

        cache = DecisionCache(populated_ws)
        index = cache.get_category_index()

        # Should have entries for the categories in the decisions
        assert isinstance(index, dict)
        assert len(index) > 0

        # Each value should be a list of decision IDs (strings)
        for category, ids in index.items():
            assert isinstance(category, str)
            assert isinstance(ids, list)
            assert all(isinstance(did, str) for did in ids)

    def test_category_index_empty_workspace(self, ws: Path):
        from agent_core.decisions import DecisionCache

        cache = DecisionCache(ws)
        index = cache.get_category_index()

        # Empty workspace should return empty index
        assert index == {}


class TestExtractFromAnalysis:
    @pytest.mark.asyncio
    async def test_returns_empty_on_invalid_response(self, ws: Path):
        from unittest.mock import AsyncMock

        from agent_core.decisions import extract_from_analysis

        mock_agent = AsyncMock()
        mock_agent.llm.chat.return_value = "not json"
        result = await extract_from_analysis(mock_agent, "analysis text")
        assert result == []


class TestExtractFromChanges:
    @pytest.mark.asyncio
    async def test_filters_candidates(self, ws: Path):
        from unittest.mock import AsyncMock

        from agent_core.decisions import extract_from_changes

        mock_agent = AsyncMock()
        mock_agent.workspace = str(ws)
        mock_agent.llm.chat.return_value = (
            '[{"title": "A", "affected_files": [], "tags": []}]'
        )
        result = await extract_from_changes(mock_agent, ["file.py"], context="task")
        assert isinstance(result, list)


class TestResolveContradictions:
    @pytest.mark.asyncio
    async def test_calls_llm(self):
        from unittest.mock import AsyncMock

        from agent_core.decisions import resolve_contradictions

        mock_agent = AsyncMock()
        mock_agent.llm.chat.return_value = "Resolution: use option A"
        d1 = {
            "id": "001",
            "title": "A",
            "decision": "X",
            "rationale": "Y",
            "affected_files": [],
            "tags": [],
        }
        d2 = {
            "id": "002",
            "title": "B",
            "decision": "Z",
            "rationale": "W",
            "affected_files": [],
            "tags": [],
        }
        result = await resolve_contradictions(mock_agent, d1, d2)
        assert "Resolution" in result


class TestCheckContradictions:
    @pytest.mark.asyncio
    async def test_empty_decisions_returns_message(self):
        from unittest.mock import AsyncMock

        from agent_core.decisions import check_contradictions

        mock_agent = AsyncMock()
        result = await check_contradictions(mock_agent, [], "new decision")
        assert "No existing decisions" in result

    @pytest.mark.asyncio
    async def test_calls_llm_with_decisions(self):
        from unittest.mock import AsyncMock

        from agent_core.decisions import check_contradictions

        mock_agent = AsyncMock()
        mock_agent.llm.chat.return_value = "No contradiction found"
        decisions = [
            {
                "id": "001",
                "title": "A",
                "decision": "X",
                "rationale": "Y",
                "affected_files": [],
                "tags": [],
            }
        ]
        result = await check_contradictions(mock_agent, decisions, "new decision")
        assert "No contradiction" in result


class TestCheckContradictionsFast:
    @pytest.mark.asyncio
    async def test_no_overlaps_returns_early(self, ws: Path):
        from unittest.mock import AsyncMock

        from agent_core.decisions import check_contradictions_fast

        mock_agent = AsyncMock()
        new_decision = {"tags": ["unique"], "affected_files": []}
        result = await check_contradictions_fast(mock_agent, new_decision, "text", ws)
        assert "No similar decisions" in result


class TestDecisionsAsSystemPrompt:
    def test_empty_when_no_decisions(self, ws: Path):
        from agent_core.decisions import decisions_as_system_prompt

        prompt = decisions_as_system_prompt(ws)
        assert prompt == ""

    def test_includes_active_decisions(self, populated_ws: Path):
        from agent_core.decisions import decisions_as_system_prompt

        prompt = decisions_as_system_prompt(populated_ws)
        assert "CRITICAL DESIGN CONSTRAINTS" in prompt
        assert "SQLite" in prompt or "retry" in prompt.lower()

    def test_filters_by_files(self, populated_ws: Path):
        from agent_core.decisions import decisions_as_system_prompt

        prompt = decisions_as_system_prompt(
            populated_ws, files=["agent_core/decisions.py"]
        )
        assert "SQLite" in prompt


class TestFilterCandidates:
    def test_removes_duplicate_titles(self, ws: Path):
        from agent_core.decisions import _filter_candidates

        add_decision(ws, title="Existing decision")
        candidates = [{"title": "Existing decision", "tags": [], "affected_files": []}]
        result = _filter_candidates(candidates, ws)
        assert len(result) == 0

    def test_keeps_new_candidates(self, ws: Path):
        from agent_core.decisions import _filter_candidates

        candidates = [{"title": "New decision", "tags": [], "affected_files": []}]
        result = _filter_candidates(candidates, ws)
        assert len(result) == 1

    def test_filters_meta_decisions(self, ws: Path):
        from agent_core.decisions import _filter_candidates

        candidates = [
            {"title": "Meta", "tags": ["decision-tracking"], "affected_files": []}
        ]
        result = _filter_candidates(candidates, ws)
        assert len(result) == 0
