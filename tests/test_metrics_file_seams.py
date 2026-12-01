"""Regression guards for the silent seams in ``agent_core.monitoring.metrics_file``.

``metrics_file`` is the shared JSONL beacon the dashboard tails.  Every one of
its failure paths used to end in a bare ``except Exception: pass`` (or
``continue``), so a broken write path, a dead tailer and a failing collector
method were all indistinguishable from "nothing happened in this workspace".

That matters beyond the dashboard: ``append_event`` is called *inside* the
try-block of ``harnessfix.scoring.record_token_histograms``, so its own silent
``pass`` would have hidden exactly the defect that helper was just fixed to
report.  These tests pin the new contract: never raise, but never vanish.
"""

from __future__ import annotations

import json
import os

import pytest


def test_append_event_warns_when_the_write_fails(tmp_path, monkeypatch, caplog) -> None:
    """A write that cannot reach the file must leave a trace, not raise."""
    from agent_core.monitoring import metrics_file as mf

    # A path inside a directory that does not exist: ``open(..., "a")`` raises.
    missing = tmp_path / "not-a-dir" / "events.jsonl"
    monkeypatch.setattr(mf, "default_events_path", lambda: missing)

    with caplog.at_level("WARNING"):
        mf.append_event("histogram", "tokens.run.total", 42.0)  # must not raise

    assert [r.levelname for r in caplog.records] == ["WARNING"]
    message = caplog.records[0].getMessage()
    assert "dropped" in message
    # The metric is named, so the dropped sample is diagnosable.
    assert "tokens.run.total" in message
    # Traceback attached (exc_info), not a bare string.
    assert caplog.records[0].exc_info is not None


def test_append_event_success_is_silent(tmp_path, monkeypatch, caplog) -> None:
    """The happy path must not log: warnings have to stay a real signal."""
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    monkeypatch.setattr(mf, "default_events_path", lambda: events)

    with caplog.at_level("WARNING"):
        mf.append_event("counter", "plans.finished.count", 1.0)

    assert caplog.records == []
    line = json.loads(events.read_text(encoding="utf-8").strip())
    assert line["name"] == "plans.finished.count"
    assert line["pid"] == os.getpid()


def test_tailer_warns_when_replay_raises(tmp_path, monkeypatch, caplog) -> None:
    """A dead tailer must not pass for a quiet workspace."""
    from agent_core.monitoring import metrics_file as mf

    def _boom(collector, path, offset):
        raise RuntimeError("replay seam is broken")

    monkeypatch.setattr(mf, "replay_new_events", _boom)

    tail = mf.make_event_tailer(tmp_path / "events.jsonl")

    with caplog.at_level("WARNING"):
        tail(object())  # must not raise

    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "tailer failed" in caplog.records[0].getMessage()
    assert caplog.records[0].exc_info is not None


def test_replay_warns_on_broken_collector_but_keeps_replaying(
    tmp_path, monkeypatch, caplog
) -> None:
    """One failing collector call is a seam defect: report it, keep going."""
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    other_pid = os.getpid() + 1
    events.write_text(
        "\n".join(
            json.dumps({"kind": "counter", "name": n, "value": 1.0, "pid": other_pid})
            for n in ("first.metric", "second.metric")
        )
        + "\n",
        encoding="utf-8",
    )

    class _FlakyCollector:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def increment_counter(self, name: str, value: float) -> None:
            if name == "first.metric":
                raise RuntimeError("collector seam is broken")
            self.seen.append(name)

    collector = _FlakyCollector()
    with caplog.at_level("WARNING"):
        offset = mf.replay_new_events(collector, events, 0)

    # The replay continued past the failure and reported the full offset.
    assert collector.seen == ["second.metric"]
    assert offset == events.stat().st_size
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    message = caplog.records[0].getMessage()
    assert "not replayed" in message
    assert "first.metric" in message


def test_malformed_line_is_skipped_without_a_warning(tmp_path, caplog) -> None:
    """A corrupt line is DATA, not a broken seam: it must stay quiet.

    Guards the opposite failure.  If every unparseable line logged a WARNING,
    the beacon would become the noisy channel its docstring argues against.
    """
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    events.write_text("{not json at all}\n", encoding="utf-8")

    class _Recorder:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def increment_counter(self, name: str, value: float) -> None:
            self.seen.append(name)

        def set_gauge(self, name: str, value: float) -> None:
            self.seen.append(name)

        def record_histogram(self, name: str, value: float) -> None:
            self.seen.append(name)

    collector = _Recorder()
    with caplog.at_level("WARNING"):
        offset = mf.replay_new_events(collector, events, 0)

    assert collector.seen == []
    assert caplog.records == []
    assert offset == events.stat().st_size


@pytest.mark.parametrize("kind", ["counter", "gauge", "histogram"])
def test_every_collector_kind_is_replayed(tmp_path, kind: str) -> None:
    """Sanity anchor: the three kinds still dispatch after the warning change."""
    from agent_core.monitoring import metrics_file as mf

    events = tmp_path / "events.jsonl"
    payload = {
        "kind": kind,
        "name": f"x.{kind}",
        "value": 2.0,
        "pid": os.getpid() + 1,
    }
    events.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    class _Recorder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, float]] = []

        def increment_counter(self, name: str, value: float) -> None:
            self.calls.append(("counter", name, value))

        def set_gauge(self, name: str, value: float) -> None:
            self.calls.append(("gauge", name, value))

        def record_histogram(self, name: str, value: float) -> None:
            self.calls.append(("histogram", name, value))

    collector = _Recorder()
    mf.replay_new_events(collector, events, 0)

    assert collector.calls == [(kind, f"x.{kind}", 2.0)]
