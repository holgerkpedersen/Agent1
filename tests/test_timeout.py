"""Characterization tests for agent_core.timeout.

Covers all timeout constants and their types/values.
"""

from __future__ import annotations

from agent_core import timeout


class TestTimeoutConstants:
    def test_http_connect_timeout(self):
        assert isinstance(timeout.HTTP_CONNECT_TIMEOUT, float)
        assert timeout.HTTP_CONNECT_TIMEOUT == 5.0

    def test_http_read_timeout(self):
        assert isinstance(timeout.HTTP_READ_TIMEOUT, float)
        assert timeout.HTTP_READ_TIMEOUT == 30.0

    def test_health_check_timeout(self):
        assert isinstance(timeout.HEALTH_CHECK_TIMEOUT, float)
        assert timeout.HEALTH_CHECK_TIMEOUT == 10.0

    def test_model_refresh_timeout(self):
        assert isinstance(timeout.MODEL_REFRESH_TIMEOUT, float)
        assert timeout.MODEL_REFRESH_TIMEOUT == 15.0

    def test_default_chat_timeout(self):
        assert isinstance(timeout.DEFAULT_CHAT_TIMEOUT, float)
        assert timeout.DEFAULT_CHAT_TIMEOUT == 600.0

    def test_model_load_timeout(self):
        assert isinstance(timeout.MODEL_LOAD_TIMEOUT, float)
        assert timeout.MODEL_LOAD_TIMEOUT == 300.0

    def test_search_command_timeout(self):
        assert isinstance(timeout.SEARCH_COMMAND_TIMEOUT, float)
        assert timeout.SEARCH_COMMAND_TIMEOUT == 30.0

    def test_compilation_check_timeout(self):
        assert isinstance(timeout.COMPILATION_CHECK_TIMEOUT, float)
        assert timeout.COMPILATION_CHECK_TIMEOUT == 30.0


class TestAllExports:
    def test_all_list_contains_expected(self):
        expected = {
            "HTTP_CONNECT_TIMEOUT",
            "HTTP_READ_TIMEOUT",
            "HEALTH_CHECK_TIMEOUT",
            "MODEL_REFRESH_TIMEOUT",
            "DEFAULT_CHAT_TIMEOUT",
            "MODEL_LOAD_TIMEOUT",
            "SEARCH_COMMAND_TIMEOUT",
            "COMPILATION_CHECK_TIMEOUT",
        }
        assert set(timeout.__all__) == expected

    def test_all_values_are_positive(self):
        for name in timeout.__all__:
            value = getattr(timeout, name)
            assert value > 0, f"{name} should be positive"
