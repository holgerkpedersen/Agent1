"""First tests for ``agent_core/commands/plan_lifecycle.py``.

The module had **no** test reference anywhere in ``tests/`` — every one of its
47 statements was unexecuted.  It is the code that actually moves a plan file
through its lifecycle and writes the ``.plans.jsonl`` audit trail, so an
untested regression there silently loses a plan file or corrupts the audit log.

Pinned here:

* ``start_plan`` renames ``plan_proposed.md`` -> ``plan_executing.md`` and
  records a ``start`` / ``executing`` audit entry.
* ``finish_plan`` / ``fail_plan`` rename to a timestamped
  ``plan_executed_<ts>.md`` / ``plan_failed_<ts>.md`` and log
  ``finish``/``executed`` and ``error``/``failed``.
* Both fall back to ``plan_proposed.md`` when the plan skipped the start phase,
  and raise ``FileNotFoundError`` when there is nothing to transition.
* The audit log is real JSONL (one parseable JSON object per line) that
  APPENDS — an existing line is never clobbered — and carries the enum values
  as plain strings, since the enum objects are not JSON serializable.
"""

from __future__ import annotations

import json
import re

import pytest

from agent_core.commands.plan_lifecycle import (
    PlanLifecycleManager,
    append_log,
)
from agent_core.commands.plan_schema import (
    PlanLogEntry,
    PlanStatus,
    PlanTransition,
)

TS_RE = re.compile(r"^\d{8}_\d{6}$")


@pytest.fixture()
def plan_dir(tmp_path):
    """A workspace with a plan directory holding a proposed plan."""
    d = tmp_path / ".plans"
    d.mkdir()
    (d / "plan_proposed.md").write_text("# Proposed Plan\n", encoding="utf-8")
    return d


def _entries(log_path):
    """Parse the JSONL audit log; fails loudly on a malformed line."""
    text = log_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ── constructor ──────────────────────────────────────────────────────────


def test_log_file_is_plans_jsonl_inside_the_plan_dir(tmp_path):
    mgr = PlanLifecycleManager(tmp_path / ".plans", tmp_path)

    assert mgr.log_file == tmp_path / ".plans" / ".plans.jsonl"
    assert mgr.workspace_root == tmp_path


# ── start_plan ───────────────────────────────────────────────────────────


def test_start_plan_renames_proposed_to_executing(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    new_path = mgr.start_plan()

    assert new_path == plan_dir / "plan_executing.md"
    assert new_path.exists()
    assert not (plan_dir / "plan_proposed.md").exists(), "the old name is gone"


def test_start_plan_logs_a_start_transition(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    mgr.start_plan()

    entries = _entries(mgr.log_file)
    assert len(entries) == 1
    assert entries[0]["transition"] == "start"
    assert entries[0]["status"] == "executing"
    assert entries[0]["plan_id"] == "plan_executing.md"


def test_start_plan_without_a_proposed_plan_raises(plan_dir):
    (plan_dir / "plan_proposed.md").unlink()
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    with pytest.raises(FileNotFoundError, match="No proposed plan found"):
        mgr.start_plan()
    assert not mgr.log_file.exists(), "a failed transition writes no audit entry"


# ── finish_plan ──────────────────────────────────────────────────────────


def test_finish_plan_renames_to_a_timestamped_executed_file(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)
    mgr.start_plan()

    done = mgr.finish_plan()

    assert done.parent == plan_dir
    assert done.name.startswith("plan_executed_")
    assert done.name.endswith(".md")
    stamp = done.stem[len("plan_executed_"):]
    assert TS_RE.match(stamp), f"unexpected timestamp shape: {stamp!r}"
    assert done.exists()
    assert not (plan_dir / "plan_executing.md").exists()


def test_finish_plan_logs_a_finish_transition(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)
    mgr.start_plan()
    done = mgr.finish_plan()

    last = _entries(mgr.log_file)[-1]
    assert last["transition"] == "finish"
    assert last["status"] == "executed"
    assert last["plan_id"] == done.name


def test_finish_plan_falls_back_to_a_proposed_plan(plan_dir):
    """A plan skipped straight to finish must still be archived."""
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    done = mgr.finish_plan()

    assert done.name.startswith("plan_executed_")
    assert done.exists()
    assert not (plan_dir / "plan_proposed.md").exists()


def test_finish_plan_with_no_plan_at_all_raises(tmp_path):
    empty = tmp_path / ".plans"
    empty.mkdir()
    mgr = PlanLifecycleManager(empty, tmp_path)

    with pytest.raises(FileNotFoundError, match="No executing plan found"):
        mgr.finish_plan()
    assert not mgr.log_file.exists()


# ── fail_plan ────────────────────────────────────────────────────────────


def test_fail_plan_renames_to_a_timestamped_failed_file(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)
    mgr.start_plan()

    failed = mgr.fail_plan()

    assert failed.name.startswith("plan_failed_")
    assert failed.name.endswith(".md")
    stamp = failed.stem[len("plan_failed_"):]
    assert TS_RE.match(stamp), f"unexpected timestamp shape: {stamp!r}"
    assert failed.exists()
    assert not (plan_dir / "plan_executing.md").exists()


def test_fail_plan_logs_an_error_transition(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)
    mgr.start_plan()
    failed = mgr.fail_plan()

    last = _entries(mgr.log_file)[-1]
    assert last["transition"] == "error"
    assert last["status"] == "failed"
    assert last["plan_id"] == failed.name


def test_fail_plan_falls_back_to_a_proposed_plan(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    failed = mgr.fail_plan()

    assert failed.name.startswith("plan_failed_")
    assert failed.exists()


def test_fail_plan_with_no_plan_at_all_raises(tmp_path):
    empty = tmp_path / ".plans"
    empty.mkdir()
    mgr = PlanLifecycleManager(empty, tmp_path)

    with pytest.raises(FileNotFoundError, match="No executing plan found"):
        mgr.fail_plan()


# ── the audit trail ──────────────────────────────────────────────────────


def test_a_full_lifecycle_appends_one_line_per_transition(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    mgr.start_plan()
    mgr.finish_plan()

    entries = _entries(mgr.log_file)
    assert [e["transition"] for e in entries] == ["start", "finish"]
    assert [e["status"] for e in entries] == ["executing", "executed"]


def test_log_entry_records_the_file_path_in_details(plan_dir):
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)

    new_path = mgr.start_plan()

    assert _entries(mgr.log_file)[0]["details"] == f"File: {new_path}"


def test_log_entry_is_json_serializable_with_plain_string_enums(plan_dir):
    """Enum members are not JSON serializable; to_dict must flatten them."""
    mgr = PlanLifecycleManager(plan_dir, plan_dir.parent)
    mgr.start_plan()

    entry = _entries(mgr.log_file)[0]
    assert isinstance(entry["transition"], str)
    assert isinstance(entry["status"], str)
    assert entry["timestamp"], "every entry carries a timestamp"


def test_append_log_keeps_existing_lines(tmp_path):
    log = tmp_path / ".plans.jsonl"
    first = PlanLogEntry(
        plan_id="a.md",
        timestamp="2026-01-01T00:00:00+00:00",
        transition=PlanTransition.SUBMIT,
        status=PlanStatus.PROPOSED,
        details="first",
    )
    second = PlanLogEntry(
        plan_id="b.md",
        timestamp="2026-01-01T00:00:01+00:00",
        transition=PlanTransition.ERROR,
        status=PlanStatus.FAILED,
        details="second",
    )

    append_log(log, first)
    append_log(log, second)

    entries = _entries(log)
    assert [e["plan_id"] for e in entries] == ["a.md", "b.md"]
    assert entries[0]["details"] == "first"
    assert entries[1]["transition"] == "error"


def test_append_log_writes_exactly_one_line_per_entry(tmp_path):
    log = tmp_path / ".plans.jsonl"
    entry = PlanLogEntry(
        plan_id="only.md",
        timestamp="2026-01-01T00:00:00+00:00",
        transition=PlanTransition.START,
        status=PlanStatus.EXECUTING,
    )

    append_log(log, entry)

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1, "one entry per line, no trailing blank entry"
    json.loads(lines[0])
