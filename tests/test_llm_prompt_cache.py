"""Characterization tests for agent_core.llm.prompt_cache.

Pins the observable contract of:
- set_current_command / get_current_command (context attribution)
- _stats_dict (hit/miss statistics calculation)
- PromptCache class (template storage, stats, eviction)
- Module-level singleton functions (get_prompt_cache, reset_prompt_cache,
  get_prompt_cache_stats)
"""

from unittest.mock import patch
from agent_core.llm.prompt_cache import (
    set_current_command,
    get_current_command,
    _stats_dict,
    PromptCache,
    get_prompt_cache,
    reset_prompt_cache,
    get_prompt_cache_stats,
)


class TestCommandContext:
    """Characterization tests for command context attribution."""

    def test_set_and_get_current_command(self):
        previous = set_current_command("analyze")
        assert get_current_command() == "analyze"
        # Restore
        set_current_command(previous)

    def test_set_current_command_returns_previous(self):
        set_current_command("first")
        prev = set_current_command("second")
        assert prev == "first"
        assert get_current_command() == "second"
        set_current_command(None)

    def test_get_current_command_default_none(self):
        # Ensure clean state
        set_current_command(None)
        assert get_current_command() is None


class TestStatsDict:
    """Characterization tests for _stats_dict helper."""

    def test_stats_dict_zero_lookups(self):
        stats = _stats_dict(0, 0)
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["total_lookups"] == 0
        assert stats["hit_rate_pct"] == 0.0

    def test_stats_dict_all_hits(self):
        stats = _stats_dict(10, 0)
        assert stats["hits"] == 10
        assert stats["misses"] == 0
        assert stats["total_lookups"] == 10
        assert stats["hit_rate_pct"] == 100.0

    def test_stats_dict_all_misses(self):
        stats = _stats_dict(0, 5)
        assert stats["hits"] == 0
        assert stats["misses"] == 5
        assert stats["total_lookups"] == 5
        assert stats["hit_rate_pct"] == 0.0

    def test_stats_dict_mixed(self):
        stats = _stats_dict(3, 7)
        assert stats["hits"] == 3
        assert stats["misses"] == 7
        assert stats["total_lookups"] == 10
        assert stats["hit_rate_pct"] == 30.0

    def test_stats_dict_rounding(self):
        stats = _stats_dict(1, 2)
        # 1/3 = 33.333... -> rounded to 33.33
        assert stats["hit_rate_pct"] == 33.33


class TestPromptCache:
    """Characterization tests for PromptCache class."""

    def test_init_empty(self):
        cache = PromptCache()
        assert cache._store == {}
        assert cache._hits == 0
        assert cache._misses == 0
        assert cache._by_command == {}

    @patch("agent_core.llm.prompt_cache.get_latest_version")
    @patch("agent_core.llm.prompt_cache.load_template")
    def test_get_template_cache_miss_then_hit(self, mock_load, mock_latest):
        # First call: miss, loads from DB
        mock_latest.return_value = 1
        mock_load.return_value = "template text"

        cache = PromptCache()
        result1 = cache.get_template("implement", "fast_codegen")

        assert result1 == "template text"
        assert cache._misses == 1
        assert cache._hits == 0
        mock_latest.assert_called_once_with("implement", "fast_codegen")
        mock_load.assert_called_once_with("implement", "fast_codegen", 1)

        # Second call: hit, returns from cache
        result2 = cache.get_template("implement", "fast_codegen")

        assert result2 == "template text"
        assert cache._misses == 1
        assert cache._hits == 1
        # DB should not be called again
        mock_latest.assert_called_once()

    @patch("agent_core.llm.prompt_cache.get_latest_version")
    def test_get_template_fallback_to_default(self, mock_latest):
        # No version in DB -> fallback to default template
        mock_latest.return_value = None

        cache = PromptCache()
        result = cache.get_template("implement", "fast_codegen")

        assert "Generate a minimal implementation" in result
        assert cache._misses == 1
        # Fallback is cached with version -1
        assert cache._store[("implement", "fast_codegen")] == (
            -1,
            result,
        )

    @patch("agent_core.llm.prompt_cache.get_latest_version")
    def test_get_template_fallback_to_generic(self, mock_latest):
        # No version in DB and no default template -> generic fallback
        mock_latest.return_value = None

        cache = PromptCache()
        result = cache.get_template("unknown_task", "unknown_profile")

        assert result == "Please analyze and respond to the following task: {task}"
        assert cache._store[("unknown_task", "unknown_profile")] == (-1, result)

    def test_get_stats_initial(self):
        cache = PromptCache()
        stats = cache.get_stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["total_lookups"] == 0
        assert stats["hit_rate_pct"] == 0.0

    def test_get_command_stats_empty(self):
        cache = PromptCache()
        stats = cache.get_command_stats()
        assert stats == {}

    @patch("agent_core.llm.prompt_cache.get_latest_version")
    def test_get_command_stats_with_context(self, mock_latest):
        mock_latest.return_value = None
        cache = PromptCache()

        # Set command context and make lookups
        set_current_command("analyze_cmd")
        cache.get_template("task1", "profile1")
        cache.get_template("task2", "profile2")
        set_current_command(None)

        stats = cache.get_command_stats()
        assert "analyze_cmd" in stats
        assert stats["analyze_cmd"]["misses"] == 2
        assert stats["analyze_cmd"]["total_lookups"] == 2

    def test_reset_stats(self):
        cache = PromptCache()
        cache._hits = 5
        cache._misses = 3
        cache._by_command["cmd1"] = {"hits": 2, "misses": 1}

        cache.reset_stats()

        assert cache._hits == 0
        assert cache._misses == 0
        assert cache._by_command == {}
        # Templates should remain cached
        # (store is not cleared by reset_stats)

    @patch("agent_core.llm.prompt_cache.save_template")
    def test_put_template(self, mock_save):
        cache = PromptCache()
        cache.put_template("implement", "fast_codegen", "new template", version=2)

        mock_save.assert_called_once_with(
            "implement", "fast_codegen", 2, "new template"
        )
        assert cache._store[("implement", "fast_codegen")] == (2, "new template")

    def test_evict_all(self):
        cache = PromptCache()
        cache._store = {
            ("task1", "profile1"): (1, "text1"),
            ("task2", "profile2"): (2, "text2"),
        }

        removed = cache.evict()

        assert removed == 2
        assert cache._store == {}

    def test_evict_by_task_type(self):
        cache = PromptCache()
        cache._store = {
            ("task1", "profile1"): (1, "text1"),
            ("task1", "profile2"): (2, "text2"),
            ("task2", "profile1"): (3, "text3"),
        }

        removed = cache.evict(task_type="task1")

        assert removed == 2
        assert ("task1", "profile1") not in cache._store
        assert ("task1", "profile2") not in cache._store
        assert ("task2", "profile1") in cache._store

    def test_evict_by_profile_type(self):
        cache = PromptCache()
        cache._store = {
            ("task1", "profile1"): (1, "text1"),
            ("task2", "profile1"): (2, "text2"),
            ("task3", "profile2"): (3, "text3"),
        }

        removed = cache.evict(profile_type="profile1")

        assert removed == 2
        assert ("task1", "profile1") not in cache._store
        assert ("task2", "profile1") not in cache._store
        assert ("task3", "profile2") in cache._store

    def test_evict_by_both(self):
        cache = PromptCache()
        cache._store = {
            ("task1", "profile1"): (1, "text1"),
            ("task1", "profile2"): (2, "text2"),
            ("task2", "profile1"): (3, "text3"),
        }

        removed = cache.evict(task_type="task1", profile_type="profile1")

        assert removed == 1
        assert ("task1", "profile1") not in cache._store
        assert ("task1", "profile2") in cache._store
        assert ("task2", "profile1") in cache._store

    @patch("agent_core.llm.prompt_cache.list_templates")
    def test_list_all(self, mock_list):
        mock_list.return_value = [
            {"task_type": "implement", "profile_type": "fast_codegen"},
            {"task_type": "fix", "profile_type": "precise"},
        ]

        cache = PromptCache()
        result = cache.list_all()

        assert len(result) == 2
        mock_list.assert_called_once()


class TestSingletonFunctions:
    """Characterization tests for module-level singleton functions."""

    def setup_method(self):
        """Reset singleton before each test."""
        reset_prompt_cache()

    def teardown_method(self):
        """Reset singleton after each test."""
        reset_prompt_cache()

    def test_get_prompt_cache_creates_singleton(self):
        cache1 = get_prompt_cache()
        cache2 = get_prompt_cache()
        assert cache1 is cache2

    def test_reset_prompt_cache_clears_singleton(self):
        cache1 = get_prompt_cache()
        reset_prompt_cache()
        cache2 = get_prompt_cache()
        assert cache1 is not cache2

    @patch("agent_core.llm.prompt_cache.get_latest_version")
    def test_get_prompt_cache_stats(self, mock_latest):
        mock_latest.return_value = None
        cache = get_prompt_cache()
        cache.get_template("task1", "profile1")

        stats = get_prompt_cache_stats()

        assert "overall" in stats
        assert "by_command" in stats
        assert stats["overall"]["misses"] == 1

    def test_get_prompt_cache_stats_empty(self):
        stats = get_prompt_cache_stats()
        assert stats["overall"]["hits"] == 0
        assert stats["overall"]["misses"] == 0
        assert stats["by_command"] == {}
