"""Edge-case coverage for the `demo_data` REPL command.

Complements ``tests/test_demo_data.py`` (which pins the dashboard end-to-end
flow through a real ``MetricsCollector`` and HTTP server): these tests pin the
argument parser, the loop/round arithmetic and the help metadata of
``DemoDataCommand``.  Each branch is driven through the real ``execute`` with a
recording stub agent, so no real collector, server or sleep is involved.
"""

from __future__ import annotations

import asyncio

import pytest

from agent_core.commands import demo_data_cmd
from agent_core.commands.demo_data_cmd import DemoDataCommand


class _StubAgent:
    """Records the synthetic activities the command feeds."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.resets = 0

    def record_demo_activity(self, activity: str, latency_ms: float = 0.0) -> dict:
        self.calls.append({"activity": activity, "latency_ms": latency_ms})
        return {"events": 3}

    def get_metrics_collector(self):  # noqa: ANN201 - minimal reset seam
        outer = self

        class _Collector:
            def reset(self) -> None:
                outer.resets += 1

        return _Collector()


def _run(args: list[str], agent: _StubAgent) -> bool:
    return asyncio.run(DemoDataCommand().execute(list(args), agent))


def test_metadata_advertises_every_flag() -> None:
    cmd = DemoDataCommand()
    assert cmd.name == "demo_data"
    help_text = cmd.help_text
    for flag in ("--activity", "--count", "--latency-ms", "--loop", "--clear"):
        assert flag in help_text


def test_activity_flag_filters_the_mix() -> None:
    """`--activity analyze` feeds only that activity, not the 5-name default."""
    agent = _StubAgent()
    assert _run(["--activity", "analyze", "--count", "3"], agent) is True
    assert [c["activity"] for c in agent.calls] == ["analyze", "analyze", "analyze"]


def test_activity_flag_without_value_is_reported(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run(["--activity"], agent) is True
    assert "--activity expects a name." in capsys.readouterr().out
    assert agent.calls == []


def test_latency_flag_reaches_the_recorder() -> None:
    agent = _StubAgent()
    assert _run(["--latency-ms", "250", "--count", "1"], agent) is True
    assert agent.calls == [{"activity": "read", "latency_ms": 250.0}]


@pytest.mark.parametrize("args", [["--latency-ms", "abc"], ["--latency-ms"]])
def test_latency_flag_rejects_bad_values(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    agent = _StubAgent()
    assert _run(args, agent) is True
    assert "--latency-ms expects milliseconds (number)." in capsys.readouterr().out
    assert agent.calls == []


def test_latency_floor_is_one_millisecond() -> None:
    """Zero/negative latency is clamped to 1 ms, never fed as 0."""
    agent = _StubAgent()
    assert _run(["--latency-ms", "0", "--count", "1"], agent) is True
    assert agent.calls[0]["latency_ms"] == 1.0


def test_count_floor_is_one() -> None:
    """`--count 0` still feeds one activity instead of none."""
    agent = _StubAgent()
    assert _run(["--count", "0"], agent) is True
    assert len(agent.calls) == 1


def test_count_flag_rejects_non_integers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run(["--count"], agent) is True
    assert "--count expects a positive integer." in capsys.readouterr().out
    assert agent.calls == []


def test_loop_rounds_repeat_the_batch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--loop 2` feeds the batch twice and sleeps once between rounds."""

    class _FakeAsyncio:
        def __init__(self) -> None:
            self.slept: list[float] = []

        async def sleep(self, seconds: float) -> None:
            self.slept.append(seconds)

    fake = _FakeAsyncio()
    monkeypatch.setattr(demo_data_cmd, "asyncio", fake)

    agent = _StubAgent()
    assert _run(["--loop", "2", "--count", "2"], agent) is True

    out = capsys.readouterr().out
    assert len(agent.calls) == 4
    assert "round 1/2: +2 events fed (running total 6)" in out
    assert "round 2/2: +2 events fed (running total 12)" in out
    assert fake.slept == [1.0]


def test_loop_flag_rejects_non_integers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run(["--loop", "x"], agent) is True
    assert "--loop expects a number of rounds." in capsys.readouterr().out
    assert agent.calls == []


def test_unknown_argument_is_reported(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run(["--bogus"], agent) is True
    assert "Unknown argument: --bogus (see help)." in capsys.readouterr().out
    assert agent.calls == []


def test_clear_resets_the_collector_without_feeding(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run(["--clear"], agent) is True
    assert agent.resets == 1
    assert agent.calls == []
    assert "metrics collector cleared." in capsys.readouterr().out


def test_done_line_points_at_the_dashboard(
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = _StubAgent()
    assert _run([], agent) is True
    out = capsys.readouterr().out
    assert "http://localhost:8081" in out
    assert len(agent.calls) == 5
