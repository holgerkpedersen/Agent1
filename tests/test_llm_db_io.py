"""Characterization tests for agent_core.llm.db_io (sqlite template/metrics store).

Every test redirects ``db_io.DB_FILE`` to a temp path so the real
``agent_memory.db`` in the workspace root is never opened or modified.
"""
from __future__ import annotations

import sqlite3

import pytest

from agent_core.llm import db_io


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """Isolated sqlite file for each test."""
    path = tmp_path / "test_memory.db"
    monkeypatch.setattr(db_io, "DB_FILE", str(path))
    db_io.init_db()
    return str(path)


def _raw(db_path: str, sql: str, params: tuple = ()) -> list[tuple]:
    """Run a query straight against the file, bypassing db_io."""
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


class TestInitDb:
    def test_creates_both_tables(self, db):
        tables = {
            row[0]
            for row in _raw(
                db, "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"prompt_templates", "prompt_metrics"} <= tables

    def test_is_idempotent(self, db):
        db_io.init_db()
        db_io.init_db()
        # Still exactly two rows in sqlite_master for our tables.
        rows = _raw(
            db,
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name IN ('prompt_templates', 'prompt_metrics')",
        )
        assert len(rows) == 2

    def test_template_columns(self, db):
        cols = [r[1] for r in _raw(db, "PRAGMA table_info(prompt_templates)")]
        assert cols == [
            "id",
            "task_type",
            "profile_type",
            "version",
            "template_text",
            "created_at",
            "updated_at",
        ]

    def test_metrics_columns(self, db):
        cols = [r[1] for r in _raw(db, "PRAGMA table_info(prompt_metrics)")]
        assert cols == [
            "id",
            "task_type",
            "profile_type",
            "version",
            "success_count",
            "failure_count",
            "avg_latency_ms",
            "updated_at",
        ]


class TestTemplateCrud:
    def test_save_then_load_roundtrip(self, db):
        db_io.save_template("code", "fast", 1, "hello prompt")
        assert db_io.load_template("code", "fast", 1) == "hello prompt"

    def test_load_missing_returns_none(self, db):
        assert db_io.load_template("nope", "fast", 1) is None

    def test_save_auto_initializes_db(self, tmp_path, monkeypatch):
        path = tmp_path / "fresh.db"
        monkeypatch.setattr(db_io, "DB_FILE", str(path))
        db_io.save_template("code", "fast", 1, "t")
        assert path.exists()
        assert db_io.load_template("code", "fast", 1) == "t"

    def test_duplicate_versions_both_stored(self, db):
        db_io.save_template("code", "fast", 1, "first")
        db_io.save_template("code", "fast", 1, "second")
        rows = _raw(db, "SELECT template_text FROM prompt_templates")
        assert len(rows) == 2
        # load_template orders by updated_at DESC LIMIT 1
        assert db_io.load_template("code", "fast", 1) in {"first", "second"}

    def test_load_scopes_by_all_three_keys(self, db):
        db_io.save_template("code", "fast", 1, "a")
        assert db_io.load_template("code", "slow", 1) is None
        assert db_io.load_template("code", "fast", 2) is None
        assert db_io.load_template("review", "fast", 1) is None

    def test_verbose_keyword_isolated(self, db):
        db_io.save_template("code", "fast", 1, "short")
        db_io.save_template("code", "verbose", 1, "long")
        assert db_io.load_template("code", "fast", 1) == "short"
        assert db_io.load_template("code", "verbose", 1) == "long"

    def test_update_template_hit(self, db):
        db_io.save_template("code", "fast", 1, "old")
        tpl_id = _raw(db, "SELECT id FROM prompt_templates")[0][0]
        assert db_io.update_template(tpl_id, "new") is True
        assert db_io.load_template("code", "fast", 1) == "new"

    def test_update_template_miss(self, db):
        assert db_io.update_template(9999, "new") is False

    def test_get_template_by_id(self, db):
        db_io.save_template("code", "fast", 3, "body")
        tpl_id = _raw(db, "SELECT id FROM prompt_templates")[0][0]
        row = db_io.get_template_by_id(tpl_id)
        assert row == {
            "id": tpl_id,
            "task_type": "code",
            "profile_type": "fast",
            "version": 3,
            "template_text": "body",
        }

    def test_get_template_by_id_missing(self, db):
        assert db_io.get_template_by_id(4242) is None

    def test_delete_template_hit(self, db):
        db_io.save_template("code", "fast", 1, "x")
        tpl_id = _raw(db, "SELECT id FROM prompt_templates")[0][0]
        assert db_io.delete_template(tpl_id) is True
        assert db_io.get_template_by_id(tpl_id) is None

    def test_delete_template_miss(self, db):
        assert db_io.delete_template(4242) is False


class TestVersions:
    def test_get_latest_version_returns_max(self, db):
        for v in (1, 5, 3):
            db_io.save_template("code", "fast", v, f"t{v}")
        assert db_io.get_latest_version("code", "fast") == 5

    def test_get_latest_version_empty_is_none(self, db):
        assert db_io.get_latest_version("code", "fast") is None

    def test_list_versions_sorted_distinct(self, db):
        for v in (3, 1, 2, 1):
            db_io.save_template("code", "fast", v, f"t{v}")
        assert db_io.list_versions("code", "fast") == [1, 2, 3]

    def test_list_versions_empty(self, db):
        assert db_io.list_versions("code", "fast") == []

    def test_versions_scoped_per_profile(self, db):
        db_io.save_template("code", "fast", 1, "a")
        db_io.save_template("code", "verbose", 9, "b")
        assert db_io.list_versions("code", "fast") == [1]
        assert db_io.get_latest_version("code", "verbose") == 9


class TestListTemplates:
    def test_list_all_empty(self, db):
        assert db_io.list_templates() == []

    def test_list_all_ordered_by_version(self, db):
        db_io.save_template("a", "p", 2, "two")
        db_io.save_template("b", "p", 1, "one")
        rows = db_io.list_templates()
        assert [r["version"] for r in rows] == [1, 2]

    def test_list_filter_by_task_type(self, db):
        db_io.save_template("code", "fast", 1, "c")
        db_io.save_template("review", "fast", 1, "r")
        rows = db_io.list_templates(task_type="code")
        assert [r["task_type"] for r in rows] == ["code"]

    def test_list_filter_by_both_keys(self, db):
        db_io.save_template("code", "fast", 1, "a")
        db_io.save_template("code", "verbose", 1, "b")
        rows = db_io.list_templates(task_type="code", profile_type="verbose")
        assert [r["template_text"] for r in rows] == ["b"]

    def test_profile_type_alone_is_ignored(self, db):
        """db_io only branches on task_type; a lone profile_type lists everything."""
        db_io.save_template("code", "fast", 1, "a")
        db_io.save_template("review", "verbose", 1, "b")
        rows = db_io.list_templates(profile_type="verbose")
        assert len(rows) == 2

    def test_list_row_shape(self, db):
        db_io.save_template("code", "fast", 1, "a")
        row = db_io.list_templates()[0]
        assert set(row) == {
            "id",
            "task_type",
            "profile_type",
            "version",
            "template_text",
        }


class TestDeleteAllTemplates:
    def test_delete_all_no_filter(self, db):
        db_io.save_template("a", "p", 1, "1")
        db_io.save_template("b", "p", 1, "2")
        assert db_io.delete_all_templates() == 2
        assert db_io.list_templates() == []

    def test_delete_all_by_task_type(self, db):
        db_io.save_template("code", "p", 1, "1")
        db_io.save_template("review", "p", 1, "2")
        assert db_io.delete_all_templates(task_type="code") == 1
        assert [r["task_type"] for r in db_io.list_templates()] == ["review"]

    def test_delete_all_by_both_keys(self, db):
        db_io.save_template("code", "fast", 1, "1")
        db_io.save_template("code", "verbose", 1, "2")
        assert db_io.delete_all_templates("code", "verbose") == 1
        assert [r["profile_type"] for r in db_io.list_templates()] == ["fast"]

    def test_delete_all_empty_returns_zero(self, db):
        assert db_io.delete_all_templates() == 0


class TestMetricsCrud:
    def test_save_then_load_roundtrip(self, db):
        db_io.save_metrics(
            "code",
            "fast",
            1,
            {"success_count": 4, "failure_count": 1, "avg_latency_ms": 12.5},
        )
        assert db_io.load_metrics("code", "fast", 1) == {
            "success_count": 4,
            "failure_count": 1,
            "avg_latency_ms": 12.5,
        }

    def test_load_missing_returns_none(self, db):
        assert db_io.load_metrics("code", "fast", 1) is None

    def test_save_defaults_for_missing_keys(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        assert db_io.load_metrics("code", "fast", 1) == {
            "success_count": 0,
            "failure_count": 0,
            "avg_latency_ms": 0.0,
        }

    def test_save_partial_metrics_defaults_rest(self, db):
        db_io.save_metrics("code", "fast", 1, {"success_count": 7})
        assert db_io.load_metrics("code", "fast", 1) == {
            "success_count": 7,
            "failure_count": 0,
            "avg_latency_ms": 0.0,
        }

    def test_update_metrics_hit(self, db):
        db_io.save_metrics("code", "fast", 1, {"success_count": 1})
        mid = _raw(db, "SELECT id FROM prompt_metrics")[0][0]
        ok = db_io.update_metrics(
            mid,
            {"success_count": 9, "failure_count": 2, "avg_latency_ms": 3.5},
        )
        assert ok is True
        assert db_io.load_metrics("code", "fast", 1) == {
            "success_count": 9,
            "failure_count": 2,
            "avg_latency_ms": 3.5,
        }

    def test_update_metrics_miss(self, db):
        assert db_io.update_metrics(9999, {"success_count": 1}) is False

    def test_update_metrics_missing_keys_reset_to_defaults(self, db):
        db_io.save_metrics(
            "code",
            "fast",
            1,
            {"success_count": 5, "failure_count": 5, "avg_latency_ms": 5.0},
        )
        mid = _raw(db, "SELECT id FROM prompt_metrics")[0][0]
        db_io.update_metrics(mid, {})
        assert db_io.load_metrics("code", "fast", 1) == {
            "success_count": 0,
            "failure_count": 0,
            "avg_latency_ms": 0.0,
        }

    def test_get_metrics_by_id(self, db):
        db_io.save_metrics(
            "code",
            "fast",
            2,
            {"success_count": 1, "failure_count": 2, "avg_latency_ms": 3.0},
        )
        mid = _raw(db, "SELECT id FROM prompt_metrics")[0][0]
        assert db_io.get_metrics_by_id(mid) == {
            "id": mid,
            "task_type": "code",
            "profile_type": "fast",
            "version": 2,
            "success_count": 1,
            "failure_count": 2,
            "avg_latency_ms": 3.0,
        }

    def test_get_metrics_by_id_missing(self, db):
        assert db_io.get_metrics_by_id(4242) is None

    def test_delete_metrics_hit(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        mid = _raw(db, "SELECT id FROM prompt_metrics")[0][0]
        assert db_io.delete_metrics(mid) is True
        assert db_io.get_metrics_by_id(mid) is None

    def test_delete_metrics_miss(self, db):
        assert db_io.delete_metrics(4242) is False


class TestListMetrics:
    def test_list_metrics_empty(self, db):
        assert db_io.list_metrics() == []

    def test_list_metrics_filter_task_type(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        db_io.save_metrics("review", "fast", 1, {})
        rows = db_io.list_metrics(task_type="code")
        assert [r["task_type"] for r in rows] == ["code"]

    def test_list_metrics_filter_both(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        db_io.save_metrics("code", "verbose", 1, {})
        rows = db_io.list_metrics("code", "fast")
        assert [r["profile_type"] for r in rows] == ["fast"]

    def test_list_metrics_ordered_by_version(self, db):
        db_io.save_metrics("code", "fast", 3, {})
        db_io.save_metrics("code", "fast", 1, {})
        assert [r["version"] for r in db_io.list_metrics()] == [1, 3]

    def test_list_metrics_row_shape(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        row = db_io.list_metrics()[0]
        assert set(row) == {
            "id",
            "task_type",
            "profile_type",
            "version",
            "success_count",
            "failure_count",
            "avg_latency_ms",
        }


class TestDeleteAllMetrics:
    def test_delete_all_metrics_no_filter(self, db):
        db_io.save_metrics("a", "p", 1, {})
        db_io.save_metrics("b", "p", 1, {})
        assert db_io.delete_all_metrics() == 2
        assert db_io.list_metrics() == []

    def test_delete_all_metrics_by_task_type(self, db):
        db_io.save_metrics("code", "p", 1, {})
        db_io.save_metrics("review", "p", 1, {})
        assert db_io.delete_all_metrics(task_type="code") == 1
        assert [r["task_type"] for r in db_io.list_metrics()] == ["review"]

    def test_delete_all_metrics_by_both(self, db):
        db_io.save_metrics("code", "fast", 1, {})
        db_io.save_metrics("code", "verbose", 1, {})
        assert db_io.delete_all_metrics("code", "fast") == 1
        assert [r["profile_type"] for r in db_io.list_metrics()] == ["verbose"]

    def test_delete_all_metrics_empty_returns_zero(self, db):
        assert db_io.delete_all_metrics() == 0


class TestTableIsolation:
    def test_templates_and_metrics_are_separate_tables(self, db):
        db_io.save_template("code", "fast", 1, "t")
        db_io.save_metrics("code", "fast", 1, {"success_count": 1})
        assert len(db_io.list_templates()) == 1
        assert len(db_io.list_metrics()) == 1
        db_io.delete_all_templates()
        assert db_io.list_metrics() != []

    def test_close_db_closes_connection(self, db):
        conn = sqlite3.connect(db)
        db_io.close_db(conn)
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
