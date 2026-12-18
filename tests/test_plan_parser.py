"""Characterization tests for agent_core.plan_execution.parser.

Covers JSON parsing, markdown ``## Tasks`` block parsing, and the auto-detect
dispatcher (parse_plan_tasks).
"""

from __future__ import annotations

import pytest

from agent_core.plan_execution.parser import (
    DEFAULT_ROLE,
    parse_plan_tasks,
    parse_tasks_from_json,
    parse_tasks_from_markdown,
)


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------
class TestParseJson:
    def test_basic_tasks_array(self):
        text = '{"tasks": [{"id": "t1", "description": "do stuff"}]}'
        tasks = parse_tasks_from_json(text)
        assert len(tasks) == 1
        assert tasks[0].id == "t1"
        assert tasks[0].description == "do stuff"
        assert tasks[0].role == DEFAULT_ROLE

    def test_bare_list(self):
        text = '[{"id": "a", "description": "x"}]'
        tasks = parse_tasks_from_json(text)
        assert len(tasks) == 1

    def test_role_and_deps(self):
        text = (
            '{"tasks": [{"id": "t1", "description": "d",'
            ' "role": "reviewer", "depends_on": ["t0"]}]}'
        )
        tasks = parse_tasks_from_json(text)
        assert tasks[0].role == "reviewer"
        assert tasks[0].depends_on == ["t0"]

    def test_deps_as_comma_string(self):
        text = '{"tasks": [{"id": "t1", "description": "d", "depends_on": "a, b"}]}'
        tasks = parse_tasks_from_json(text)
        assert tasks[0].depends_on == ["a", "b"]

    def test_missing_id_raises(self):
        text = '{"tasks": [{"description": "no id"}]}'
        with pytest.raises(ValueError, match="missing 'id'"):
            parse_tasks_from_json(text)

    def test_missing_description_raises(self):
        text = '{"tasks": [{"id": "t1"}]}'
        with pytest.raises(ValueError, match="missing 'description'"):
            parse_tasks_from_json(text)

    def test_non_dict_task_raises(self):
        text = '{"tasks": ["not a dict"]}'
        with pytest.raises(ValueError, match="not an object"):
            parse_tasks_from_json(text)

    def test_no_tasks_key_raises(self):
        text = '{"items": []}'
        with pytest.raises(ValueError, match="'tasks' array"):
            parse_tasks_from_json(text)


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------
class TestParseMarkdown:
    def test_no_heading_returns_empty(self):
        assert parse_tasks_from_markdown("# Plan\nNo tasks here") == []

    def test_simple_task_list(self):
        md = "## Tasks\n- t1: first task\n- t2: second task"
        tasks = parse_tasks_from_markdown(md)
        assert len(tasks) == 2
        assert tasks[0].id == "t1"
        assert tasks[1].id == "t2"

    def test_role_annotation(self):
        md = "## Tasks\n- t1: build it (role: implementer)"
        tasks = parse_tasks_from_markdown(md)
        assert tasks[0].role == "implementer"

    def test_deps_annotation(self):
        md = "## Tasks\n- t2: next step, deps: t1"
        tasks = parse_tasks_from_markdown(md)
        assert tasks[0].depends_on == ["t1"]

    def test_stops_at_next_heading(self):
        md = "## Tasks\n- t1: a\n# Next Section\n- t2: should not appear"
        tasks = parse_tasks_from_markdown(md)
        assert len(tasks) == 1

    def test_h3_heading_also_works(self):
        md = "### Tasks\n- x1: something"
        tasks = parse_tasks_from_markdown(md)
        assert len(tasks) == 1


# ---------------------------------------------------------------------------
# Auto-detect dispatcher
# ---------------------------------------------------------------------------
class TestParsePlanTasks:
    def test_auto_json(self):
        text = '{"tasks": [{"id": "j1", "description": "json task"}]}'
        tasks = parse_plan_tasks(text)
        assert tasks[0].id == "j1"

    def test_auto_markdown(self):
        text = "## Tasks\n- m1: md task"
        tasks = parse_plan_tasks(text)
        assert tasks[0].id == "m1"

    def test_explicit_json_format(self):
        text = '[{"id": "e1", "description": "explicit"}]'
        tasks = parse_plan_tasks(text, fmt="json")
        assert tasks[0].id == "e1"

    def test_explicit_md_format(self):
        text = "## Tasks\n- e2: explicit md"
        tasks = parse_plan_tasks(text, fmt="md")
        assert tasks[0].id == "e2"

    def test_auto_falls_back_to_markdown_on_bad_json(self):
        # Starts with '{' but is not valid JSON -> falls back to markdown
        text = "{not json}\n## Tasks\n- f1: fallback"
        tasks = parse_plan_tasks(text)
        assert tasks[0].id == "f1"

    def test_empty_text_returns_empty(self):
        assert parse_plan_tasks("") == []
