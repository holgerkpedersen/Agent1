"""Regression tests for data file rotation (improvement #1).

Append-only JSONL logs in this workspace grow unbounded:
- ``.metrics_events.jsonl`` (repo root, ~1.8 MB)
- ``.autonomous_decisions.jsonl`` (~960 KB)
- ``.discrepancies.jsonl`` (~111 KB)

``turn_log.jsonl`` already has a 500-line bound in ``run_utils.append_turn_log``;
these tests cover the three files that do not.  The rotation helper must:
- keep the newest *max_lines* lines,
- never raise (bookkeeping must not break the caller),
- be idempotent when the file is already small,
- leave a trace (INFO) when it actually rotates.
"""

from __future__ import annotations

import json



def _write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )


def _read_jsonl(path):
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


# ── rotate_jsonl ────────────────────────────────────────────────────────────


def test_rotate_keeps_newest_lines(tmp_path, caplog):
    """Rotation keeps the newest max_lines and drops older ones."""
    from agent_core.monitoring.data_rotation import rotate_jsonl

    fp = tmp_path / "events.jsonl"
    _write_jsonl(fp, [{"i": i} for i in range(10)])

    with caplog.at_level("INFO"):
        rotated = rotate_jsonl(fp, max_lines=5)

    assert rotated is True
    kept = _read_jsonl(fp)
    assert [r["i"] for r in kept] == [5, 6, 7, 8, 9]


def test_rotate_noop_when_small(tmp_path, caplog):
    """A file under the bound is left untouched and reports no rotation."""
    from agent_core.monitoring.data_rotation import rotate_jsonl

    fp = tmp_path / "events.jsonl"
    _write_jsonl(fp, [{"i": i} for i in range(3)])

    with caplog.at_level("INFO"):
        rotated = rotate_jsonl(fp, max_lines=10)

    assert rotated is False
    assert len(_read_jsonl(fp)) == 3


def test_rotate_missing_file_is_noop(tmp_path):
    """A missing file must not raise and reports no rotation."""
    from agent_core.monitoring.data_rotation import rotate_jsonl

    fp = tmp_path / "does-not-exist.jsonl"
    assert rotate_jsonl(fp, max_lines=5) is False


def test_rotate_never_raises_on_unreadable(tmp_path, monkeypatch):
    """I/O failures are swallowed: rotation must never break the caller."""
    from agent_core.monitoring import data_rotation

    fp = tmp_path / "events.jsonl"
    _write_jsonl(fp, [{"i": i} for i in range(10)])

    def _boom(*a, **k):
        raise OSError("disk on fire")

    monkeypatch.setattr(data_rotation.os, "replace", _boom)
    # Must not raise even though the atomic rewrite fails.
    assert data_rotation.rotate_jsonl(fp, max_lines=5) is False


def test_rotate_logs_when_it_rotates(tmp_path, caplog):
    """An actual rotation leaves an INFO trace (visible, not silent)."""
    from agent_core.monitoring.data_rotation import rotate_jsonl

    fp = tmp_path / "events.jsonl"
    _write_jsonl(fp, [{"i": i} for i in range(10)])

    with caplog.at_level("INFO"):
        rotate_jsonl(fp, max_lines=5)

    assert any("rotated" in r.getMessage().lower() for r in caplog.records)


# ── append_event rotation hook ──────────────────────────────────────────────


def test_append_event_rotates_when_over_bound(tmp_path, monkeypatch):
    """append_event triggers rotation once the file exceeds the bound."""
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    monkeypatch.setattr(mf, "default_events_path", lambda: events)
    # Seed a file already over the bound.
    _write_jsonl(events, [{"kind": "counter", "name": f"old.{i}", "value": 1.0,
                           "pid": 99999} for i in range(mf.EVENTS_MAX_LINES + 5)])

    mf.append_event("counter", "fresh.metric", 1.0)

    lines = _read_jsonl(events)
    assert len(lines) <= mf.EVENTS_MAX_LINES + 1  # rotation keeps bound, +1 new line
    assert lines[-1]["name"] == "fresh.metric"


def test_append_event_small_file_not_rotated(tmp_path, monkeypatch):
    """A small file is appended to without any rewrite."""
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    monkeypatch.setattr(mf, "default_events_path", lambda: events)
    _write_jsonl(events, [{"kind": "counter", "name": "a", "value": 1.0, "pid": 99999}])

    mf.append_event("counter", "b", 2.0)

    lines = _read_jsonl(events)
    assert [ln["name"] for ln in lines] == ["a", "b"]


# ── autonomous log rotation ─────────────────────────────────────────────────


def test_record_autonomous_decisions_rotates_log(tmp_path):
    """The autonomous-decision log is bounded after recording."""
    from agent_core.decisions import (
        AUTONOMOUS_LOG_FILE,
        record_autonomous_decisions,
        AUTONOMOUS_LOG_MAX_LINES,
    )

    ws = tmp_path
    # Seed the log over the bound.
    fp = ws / AUTONOMOUS_LOG_FILE
    _write_jsonl(fp, [{"title": f"old-{i}", "detected_at": "2026-01-01"}
                      for i in range(AUTONOMOUS_LOG_MAX_LINES + 10)])

    record_autonomous_decisions(ws, [{"title": "new decision", "context": "c"}])

    lines = _read_jsonl(fp)
    assert len(lines) <= AUTONOMOUS_LOG_MAX_LINES + 1
    assert any(ln.get("title") == "new decision" for ln in lines)


# ── discrepancy log rotation ────────────────────────────────────────────────


def test_record_discrepancy_rotates_log(tmp_path):
    """The discrepancy log is bounded after recording."""
    from agent_core.decisions import (
        DISCREPANCIES_FILE,
        record_discrepancy,
        DISCREPANCIES_MAX_LINES,
    )

    ws = tmp_path
    fp = ws / DISCREPANCIES_FILE
    _write_jsonl(fp, [{"discrepancy_type": "old", "i": i}
                      for i in range(DISCREPANCIES_MAX_LINES + 10)])

    record_discrepancy(ws, {"discrepancy_type": "fresh", "detail": "x"})

    lines = _read_jsonl(fp)
    assert len(lines) <= DISCREPANCIES_MAX_LINES + 1
    assert any(ln.get("discrepancy_type") == "fresh" for ln in lines)
