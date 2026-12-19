"""Tests for ``agent_core/commands/perf_cmd.py`` (perf dashboard command).

Covers the persisted :class:`PerfTracker` (load / save / summary / detail /
reset, including the never-raise failure paths) and the whole
:class:`PerfCommand` surface: the summary table, ``--detail``, ``--reset``,
``--html`` export and the prompt-cache stats block.

Everything works against the real module; only the state file path and the
prompt-cache entry points are monkeypatched, so no test writes the developer's
live ``perf_history.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent_core.commands.perf_cmd as perf_cmd
import agent_core.llm.prompt_cache as prompt_cache
from agent_core.commands.perf_cmd import PerfCommand, PerfTracker


@pytest.fixture()
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the tracker at a tmp history file with a clean in-memory state."""
    path = tmp_path / "perf_history.json"
    monkeypatch.setattr(perf_cmd, "PERF_HISTORY_JSON_PATH", str(path))
    monkeypatch.setattr(PerfTracker, "_records", [])
    monkeypatch.setattr(PerfTracker, "_loaded", False)
    return path


class TestPerfTrackerPersistence:
    def test_record_appends_fields_and_saves(self, history: Path) -> None:
        PerfTracker.record("read", 1.25, "hello")
        assert history.exists()
        records = PerfTracker.detail()
        assert len(records) == 1
        entry = records[0]
        assert entry["command"] == "read"
        assert entry["elapsed_s"] == 1.25
        assert entry["input_len"] == 5
        assert "T" in entry["timestamp"]

    def test_round_trips_through_the_file(self, history: Path, monkeypatch) -> None:
        PerfTracker.record("search", 0.5, "abc")
        monkeypatch.setattr(PerfTracker, "_records", [])
        monkeypatch.setattr(PerfTracker, "_loaded", False)
        assert [r["command"] for r in PerfTracker.detail()] == ["search"]

    def test_load_ignores_missing_file(self, history: Path) -> None:
        assert PerfTracker.detail() == []

    def test_load_survives_corrupt_json(self, history: Path) -> None:
        history.write_text("{not json", encoding="utf-8")
        assert PerfTracker.detail() == []

    def test_load_ignores_non_list_payload(self, history: Path) -> None:
        history.write_text(json.dumps({"command": "read"}), encoding="utf-8")
        assert PerfTracker.detail() == []

    def test_load_filters_non_dict_entries(self, history: Path) -> None:
        history.write_text(json.dumps(["junk", {"command": "x"}]), encoding="utf-8")
        assert [r["command"] for r in PerfTracker.detail()] == ["x"]

    def test_load_caps_to_newest_records(self, history: Path) -> None:
        payload = [{"command": f"c{i}"} for i in range(perf_cmd._PERF_HISTORY_MAX + 5)]
        history.write_text(json.dumps(payload), encoding="utf-8")
        records = PerfTracker.detail()
        assert len(records) == perf_cmd._PERF_HISTORY_MAX
        assert records[-1]["command"] == f"c{perf_cmd._PERF_HISTORY_MAX + 4}"

    def test_save_failure_never_raises(self, history: Path, monkeypatch) -> None:
        def boom(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(perf_cmd.os, "replace", boom)
        PerfTracker.record("read", 1.0)  # must not raise
        assert PerfTracker.detail()[-1]["command"] == "read"

    def test_ensure_loaded_is_idempotent(self, history: Path, monkeypatch) -> None:
        PerfTracker.record("read", 1.0)
        # Second call must not re-read the file (early return on _loaded).
        history.write_text("[]", encoding="utf-8")
        assert [r["command"] for r in PerfTracker.detail()] == ["read"]


class TestPerfTrackerSummary:
    def test_summary_aggregates_and_sorts_by_total_desc(
        self, history: Path
    ) -> None:
        PerfTracker.record("read", 1.0)
        PerfTracker.record("read", 3.0)
        PerfTracker.record("search", 1.0)
        summary = PerfTracker.summary()
        assert [s["command"] for s in summary] == ["read", "search"]
        top = summary[0]
        assert top["calls"] == 2
        assert top["total"] == "4.0s"
        assert top["avg"] == "2.0s"
        assert top["max"] == "3.0s"
        assert top["last"] == "3.0s"

    def test_summary_is_empty_without_records(self, history: Path) -> None:
        assert PerfTracker.summary() == []

    def test_reset_clears_records_and_file(self, history: Path) -> None:
        PerfTracker.record("read", 1.0)
        PerfTracker.reset()
        assert PerfTracker.detail() == []
        assert json.loads(history.read_text(encoding="utf-8")) == []


class TestPromptCacheHelpers:
    def test_stats_returns_real_shape(self) -> None:
        prompt_cache.reset_prompt_cache()
        data = perf_cmd._prompt_cache_stats()
        assert set(data) == {"overall", "by_command"}

    def test_stats_returns_empty_on_failure(self, monkeypatch) -> None:
        def boom():
            raise RuntimeError("cache unavailable")

        monkeypatch.setattr(prompt_cache, "get_prompt_cache_stats", boom)
        assert perf_cmd._prompt_cache_stats() == {}

    def test_reset_stats_is_a_noop_on_failure(self, monkeypatch) -> None:
        def boom():
            raise RuntimeError("cache unavailable")

        monkeypatch.setattr(prompt_cache, "get_prompt_cache", boom)
        perf_cmd._reset_prompt_cache_stats()  # must not raise


class TestPerfCommandMetadata:
    def test_name_and_help_text(self) -> None:
        cmd = PerfCommand()
        assert cmd.name == "perf"
        assert cmd.help_text.startswith("perf [--detail|--reset|--html] - ")
        assert "performance dashboard" in cmd.help_text


class TestPerfCommandExecute:
    def test_reset_clears_stats(self, history: Path, capsys) -> None:
        PerfTracker.record("read", 1.0)
        assert _run(PerfCommand(), ["--reset"]) is True
        assert "cleared" in capsys.readouterr().out
        assert PerfTracker.detail() == []

    def test_summary_with_no_records(self, history: Path, capsys) -> None:
        assert _run(PerfCommand(), []) is True
        out = capsys.readouterr().out
        assert "No commands executed yet." in out
        assert "Prompt cache (templates):" in out

    def test_summary_prints_table_with_totals(self, history: Path, capsys) -> None:
        PerfTracker.record("read", 1.5, "abc")
        PerfTracker.record("search", 0.5, "de")
        PerfTracker.record("custom", 2.0, "input")
        assert _run(PerfCommand(), []) is True
        out = capsys.readouterr().out
        assert "Commands: 3" in out
        assert "Runtime: 4.0s" in out
        assert "Input: 10 chars" in out
        assert "LLM calls: ~1" in out  # read/search excluded, custom counted
        assert "custom" in out

    def test_detail_with_no_records(self, history: Path, capsys) -> None:
        assert _run(PerfCommand(), ["--detail"]) is True
        out = capsys.readouterr().out
        assert "No commands executed yet." in out

    def test_detail_lists_each_execution(self, history: Path, capsys) -> None:
        PerfTracker.record("read", 1.5, "abc")
        assert _run(PerfCommand(), ["--detail"]) is True
        out = capsys.readouterr().out
        assert "Execution log (1 entries)" in out
        assert "read" in out
        assert "1.5s" in out
        assert "(3 chars)" in out

    def test_detail_handles_timestamp_without_t(self, history: Path, capsys) -> None:
        PerfTracker.record("read", 1.0)
        PerfTracker._records[0]["timestamp"] = "12:30:00"
        assert _run(PerfCommand(), ["--detail"]) is True
        assert "12:30:00" in capsys.readouterr().out

    def test_html_export_writes_dashboard(
        self, history: Path, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        PerfTracker.record("read", 1.5, "abc")
        assert _run(PerfCommand(), ["--html"]) is True
        out = capsys.readouterr().out
        assert "Dashboard exported to performance_dashboard.html" in out
        html = (tmp_path / "performance_dashboard.html").read_text(encoding="utf-8")
        assert "Agent1 Performance Dashboard" in html
        assert "Command Summary" in html
        assert "<td>read</td>" in html
        # No attributed lookups yet -> placeholder row instead of an empty body.
        assert "No attributed template lookups yet." in html

    def test_html_export_renders_prompt_cache_rows(
        self, history: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        stats = {
            "overall": {
                "hits": 3,
                "misses": 1,
                "total_lookups": 4,
                "hit_rate_pct": 75.0,
            },
            "by_command": {
                "decide": {
                    "hits": 3,
                    "misses": 1,
                    "total_lookups": 4,
                    "hit_rate_pct": 75.0,
                }
            },
        }
        monkeypatch.setattr(perf_cmd, "_prompt_cache_stats", lambda: stats)
        PerfTracker.record("decide", 2.0)
        assert _run(PerfCommand(), ["--html"]) is True
        html = (tmp_path / "performance_dashboard.html").read_text(encoding="utf-8")
        assert "<td>decide</td><td>3</td><td>1</td><td>4</td><td>75.0%</td>" in html
        assert "3 hits / 1 misses" in html

    def test_html_export_without_any_records(
        self, history: Path, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        monkeypatch.chdir(tmp_path)
        assert _run(PerfCommand(), ["--html"]) is True
        html = (tmp_path / "performance_dashboard.html").read_text(encoding="utf-8")
        assert "0.0s" in html
        assert "No attributed template lookups yet." in html


class TestPrintPromptCache:
    def test_prints_overall_and_per_command_rows(self, monkeypatch, capsys) -> None:
        stats = {
            "overall": {
                "hits": 5,
                "misses": 2,
                "total_lookups": 7,
                "hit_rate_pct": 71.4,
            },
            "by_command": {
                "decide": {
                    "hits": 5,
                    "misses": 2,
                    "total_lookups": 7,
                    "hit_rate_pct": 71.4,
                }
            },
        }
        monkeypatch.setattr(perf_cmd, "_prompt_cache_stats", lambda: stats)
        PerfCommand._print_prompt_cache()
        out = capsys.readouterr().out
        assert "5 hits / 2 misses" in out
        assert "7 lookups, 71.4% hit rate" in out
        assert "decide" in out

    def test_prints_placeholder_when_no_attributed_lookups(
        self, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(perf_cmd, "_prompt_cache_stats", lambda: {})
        PerfCommand._print_prompt_cache()
        out = capsys.readouterr().out
        assert "Per-command: no attributed template lookups yet." in out

    def test_tolerates_non_dict_stats(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(perf_cmd, "_prompt_cache_stats", lambda: "nope")
        PerfCommand._print_prompt_cache()
        out = capsys.readouterr().out
        assert "0 hits / 0 misses" in out


def _run(command: PerfCommand, args: list[str]) -> bool:
    """Execute *command* against a dummy agent (perf never touches it)."""
    import asyncio

    return asyncio.run(command.execute(args, object()))
