"""Characterization tests for agent_core.timeout."""

from __future__ import annotations

import agent_core.timeout as timeout_mod


class TestTimeoutConstants:
    def test_all_constants_are_positive_floats(self):
        for name in timeout_mod.__all__:
            value = getattr(timeout_mod, name)
            assert isinstance(value, float), f"{name} is not a float"
            assert value > 0, f"{name} should be positive"

    def test_http_connect_less_than_read(self):
        assert timeout_mod.HTTP_CONNECT_TIMEOUT < timeout_mod.HTTP_READ_TIMEOUT

    def test_health_check_quick(self):
        assert timeout_mod.HEALTH_CHECK_TIMEOUT <= 15.0

    def test_chat_timeout_is_longest(self):
        longest = max(getattr(timeout_mod, n) for n in timeout_mod.__all__)
        assert timeout_mod.DEFAULT_CHAT_TIMEOUT == longest

    def test_all_exports_exist(self):
        for name in timeout_mod.__all__:
            assert hasattr(timeout_mod, name), f"{name} missing from module"
