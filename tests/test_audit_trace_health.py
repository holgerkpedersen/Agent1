"""Regression tests for the audit trace-health metric (research Finding 2).

The interrupted-run ratio used to require ``len(graph.steps) >= 3`` before a
trace without ``loop_end`` counted as interrupted, which hid 406 of 541
interrupted traces (303 stop at task_begin, 123 at step_start, 83 at
tool_call, 29 at guard_triggered).  Any trace with at least one step and no
``loop_end`` is an interrupted run; a zero-step file is a stub, not a run.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from harnessfix.tracing import KIND_TOOL_CALL, KIND_TOOL_RESULT, TraceWriter


def _load_audit_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_invariants.py"
    spec = importlib.util.spec_from_file_location("audit_inv_trace_health", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_trace(directory: Path, task_id: str, kinds: list[str]) -> None:
    writer = TraceWriter(task_id=task_id, directory=directory)
    for kind in kinds:
        if kind == "loop_end":
            writer.emit(
                {"kind": "loop_end", "layer": "lifecycle", "outcome": "completed"}
            )
        else:
            writer.emit({"kind": kind, "layer": "tool_interface", "tool": "read"})
    writer.close()


def test_short_interrupted_traces_are_counted(tmp_path, monkeypatch):
    """One- and two-step traces without loop_end count as interrupted, and the
    metric reports how many of them stopped before step 3."""
    mod = _load_audit_module()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    traces = tmp_path / "reports" / "traces"
    traces.mkdir(parents=True)

    _write_trace(traces, "one_step", [KIND_TOOL_CALL])
    _write_trace(traces, "two_step", [KIND_TOOL_CALL, KIND_TOOL_RESULT])
    _write_trace(
        traces, "three_step", [KIND_TOOL_CALL, KIND_TOOL_RESULT, KIND_TOOL_CALL]
    )
    _write_trace(traces, "complete", [KIND_TOOL_CALL, KIND_TOOL_RESULT, "loop_end"])

    n_traces, n_interrupted, _verdict, n_short = mod._trace_health()

    assert n_traces == 4
    # Every trace without loop_end is interrupted - including the short ones
    # the old ``>= 3 steps`` filter dropped.
    assert n_interrupted == 3
    # ...and the two that stopped before step 3 are reported separately.
    assert n_short == 2


def test_missing_traces_dir_still_returns_four_values(tmp_path, monkeypatch):
    """Regression: the early return gave 3 values while the caller unpacks 4.

    With no ``reports/traces`` directory ``mod.main()`` crashed with
    ``ValueError: not enough values to unpack (expected 4, got 3)``, which
    made the audit script unusable on a fresh clone.
    """
    mod = _load_audit_module()
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    result = mod._trace_health()

    assert len(result) == 4
    assert result == (0, 0, None, 0)


def test_main_reports_the_short_interrupted_count(tmp_path, monkeypatch, capsys):
    mod = _load_audit_module()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    traces = tmp_path / "reports" / "traces"
    traces.mkdir(parents=True)
    _write_trace(traces, "one_step", [KIND_TOOL_CALL])
    monkeypatch.setattr("sys.argv", ["audit_invariants.py"])

    mod.main()

    out = capsys.readouterr().out
    assert "1 interrupted" in out, out
    assert "1 of them stopped before step 3" in out, out
