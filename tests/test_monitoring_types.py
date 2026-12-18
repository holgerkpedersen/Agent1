"""Characterization tests for agent_core.monitoring.types."""

from __future__ import annotations

import time
from agent_core.monitoring.types import (
    MetricType,
    MetricData,
    AlertRule,
    AlertEvent,
)


class TestMetricType:
    def test_enum_values(self):
        assert MetricType.COUNTER.value == "counter"
        assert MetricType.GAUGE.value == "gauge"
        assert MetricType.HISTOGRAM.value == "histogram"
        assert MetricType.TIMER.value == "timer"

    def test_all_members_exist(self):
        members = list(MetricType)
        assert len(members) == 4


class TestMetricData:
    def test_basic_construction(self):
        ts = time.time()
        metric = MetricData(
            name="test_metric",
            value=42.5,
            timestamp=ts,
            metric_type=MetricType.GAUGE,
        )
        assert metric.name == "test_metric"
        assert metric.value == 42.5
        assert metric.timestamp == ts
        assert metric.metric_type == MetricType.GAUGE
        assert metric.tags == {}

    def test_with_tags(self):
        metric = MetricData(
            name="cpu_usage",
            value=75.0,
            timestamp=time.time(),
            metric_type=MetricType.GAUGE,
            tags={"host": "server1", "region": "us-east"},
        )
        assert metric.tags["host"] == "server1"
        assert metric.tags["region"] == "us-east"


class TestAlertRule:
    def test_basic_construction(self):
        rule = AlertRule(
            name="high_cpu",
            metric_name="cpu_usage",
            threshold=90.0,
            comparison_operator=">",
            severity="warning",
        )
        assert rule.name == "high_cpu"
        assert rule.metric_name == "cpu_usage"
        assert rule.threshold == 90.0
        assert rule.comparison_operator == ">"
        assert rule.severity == "warning"
        assert rule.cooldown_seconds == 60

    def test_custom_cooldown(self):
        rule = AlertRule(
            name="custom",
            metric_name="metric",
            threshold=1.0,
            comparison_operator="<",
            severity="critical",
            cooldown_seconds=300,
        )
        assert rule.cooldown_seconds == 300


class TestAlertEvent:
    def test_basic_construction(self):
        ts = time.time()
        event = AlertEvent(
            rule_name="high_cpu",
            triggered_at=ts,
            current_value=95.0,
            threshold=90.0,
            severity="warning",
            message="CPU usage exceeded 90%",
        )
        assert event.rule_name == "high_cpu"
        assert event.triggered_at == ts
        assert event.current_value == 95.0
        assert event.threshold == 90.0
        assert event.severity == "warning"
        assert event.message == "CPU usage exceeded 90%"


class TestExports:
    def test_all_exports_exist(self):
        from agent_core.monitoring import types

        for name in types.__all__:
            assert hasattr(types, name), f"{name} missing"
