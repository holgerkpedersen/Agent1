"""Persistence-contract tests for agent_core.plan_execution.runner.run_plan.

Covers the #108 filesystem contract: dep_<id>_result.json and
plan_execution_report.md are written per terminal task when plan_dir is set.
Also covers task failure propagation and wave execution ordering.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core.plan_execution import PlanTask, run_plan


def _make_executor_factory(fail_ids: set[str] | None = None):
    """Return an executor_factory that succeeds (or fails for fail_ids)."""
    fail_ids = fail_ids or set()

    def make(task: PlanTask):
        async def exec_fn(input_data):
            if task.id in fail_ids:
                raise RuntimeError(f"task {task.id} exploded")
            return {
                "success": True,
                "result": f"done-{task.id}",
                "summary": f"s-{task.id}",
            }

        return exec_fn

    return make


@pytest.mark.anyio
async def test_persistence_writes_dep_results_and_report(tmp_path: Path) -> None:
    """Each completed task produces dep_<id>_result.json and a report line."""
    tasks = [
        PlanTask(id="T0", description="first"),
        PlanTask(id="T1", description="second", depends_on=["T0"]),
    ]
    snapshot = await run_plan(
        agent=None,
        tasks=tasks,
        executor_factory=_make_executor_factory(),
        plan_dir=str(tmp_path),
    )

    # Both tasks completed.
    assert all(t["status"] == "completed" for t in snapshot["tasks"])

    # dep result files exist and contain the summarized result.
    for tid in ("T0", "T1"):
        dep_file = tmp_path / f"dep_{tid}_result.json"
        assert dep_file.exists(), f"missing {dep_file}"
        data = json.loads(dep_file.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    # Report file has one line per task.
    report = tmp_path / "plan_execution_report.md"
    assert report.exists()
    lines = report.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert any("[T0]" in ln and "completed" in ln for ln in lines)
    assert any("[T1]" in ln and "completed" in ln for ln in lines)


@pytest.mark.anyio
async def test_persistence_records_failed_task(tmp_path: Path) -> None:
    """A failing task writes dep_<id>_result.json with the error and marks 'failed'."""
    tasks = [
        PlanTask(id="A", description="ok"),
        PlanTask(id="B", description="will fail"),
    ]
    snapshot = await run_plan(
        agent=None,
        tasks=tasks,
        executor_factory=_make_executor_factory(fail_ids={"B"}),
        plan_dir=str(tmp_path),
    )

    by_id = {t["task_id"]: t for t in snapshot["tasks"]}
    assert by_id["A"]["status"] == "completed"
    # B should be failed (the scheduler catches the exception).
    assert by_id["B"]["status"] in ("failed", "error")

    report = tmp_path / "plan_execution_report.md"
    lines = report.read_text(encoding="utf-8").strip().splitlines()
    assert any("[B]" in ln and "failed" in ln for ln in lines)


@pytest.mark.anyio
async def test_no_plan_dir_means_no_files(tmp_path: Path) -> None:
    """Without plan_dir, no persistence files are written."""
    tasks = [PlanTask(id="X", description="solo")]
    snapshot = await run_plan(
        agent=None,
        tasks=tasks,
        executor_factory=_make_executor_factory(),
        plan_dir=None,
    )
    assert snapshot["tasks"][0]["status"] == "completed"
    # No dep results or report should have been written (scheduler may create
    # its own runtime_state dir, which is not our concern).
    assert not list(tmp_path.glob("dep_*_result.json"))
    assert not (tmp_path / "plan_execution_report.md").exists()


@pytest.mark.anyio
async def test_dry_run_with_plan_dir_writes_nothing(tmp_path: Path) -> None:
    """dry_run=True returns the snapshot but does not execute or persist."""
    tasks = [PlanTask(id="D", description="dry")]
    snapshot = await run_plan(
        agent=None,
        tasks=tasks,
        dry_run=True,
        executor_factory=_make_executor_factory(),
        plan_dir=str(tmp_path),
    )
    assert snapshot["tasks"][0]["status"] == "pending"
    # No dep results or report should have been written.
    assert not list(tmp_path.glob("dep_*_result.json"))
    assert not (tmp_path / "plan_execution_report.md").exists()


@pytest.mark.anyio
async def test_wave_execution_respects_dependencies(tmp_path: Path) -> None:
    """Tasks in later waves see their dependencies' results in input_data."""
    seen_inputs: dict[str, list[str]] = {}

    def make(task: PlanTask):
        async def exec_fn(input_data):
            seen_inputs[task.id] = sorted(input_data.keys())
            return {"success": True, "result": f"r-{task.id}"}

        return exec_fn

    tasks = [
        PlanTask(id="W0", description="wave0"),
        PlanTask(id="W1", description="wave1", depends_on=["W0"]),
        PlanTask(id="W2", description="wave2", depends_on=["W1"]),
    ]
    await run_plan(
        agent=None,
        tasks=tasks,
        executor_factory=make,
        plan_dir=str(tmp_path),
    )

    assert seen_inputs["W0"] == []
    assert "W0" in seen_inputs["W1"]
    assert "W1" in seen_inputs["W2"]


@pytest.mark.anyio
async def test_input_data_captured_on_snapshot(tmp_path: Path) -> None:
    """The snapshot records input_data per task so callers can audit flow."""
    tasks = [
        PlanTask(id="S0", description="a"),
        PlanTask(id="S1", description="b", depends_on=["S0"]),
    ]
    snapshot = await run_plan(
        agent=None,
        tasks=tasks,
        executor_factory=_make_executor_factory(),
        plan_dir=str(tmp_path),
    )
    by_id = {t["task_id"]: t for t in snapshot["tasks"]}
    assert "input_data" in by_id["S0"]
    assert "S0" in by_id["S1"]["input_data"]
