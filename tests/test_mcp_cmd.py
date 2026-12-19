"""Tests for the `mcp` REPL command (agent_core/commands/mcp_cmd.py).

Drives the REAL command class against a manager pointed at a temp mcp.json,
with output captured.  The repo-root mcp.json is never touched.
"""

from __future__ import annotations

import asyncio
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from agent_core.commands.mcp_cmd import MCPCommand
from agent_core.mcp.config import save_mcp_servers, validate_entry
from agent_core.mcp.manager import McpManager, get_manager

FIXTURE = [
    sys.executable,
    str(Path(__file__).parent / "fixtures" / "fake_mcp_server.py"),
]


@pytest.fixture()
def cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MCPCommand:
    """A command whose manager uses a temp config pre-loaded with the fake server.

    Yields the command and then tears the manager down: ``mcp connect fake``
    spawns a real ``fake_mcp_server.py`` child, and a test that connects
    without an explicit ``mcp disconnect`` used to leak that child into the
    developer's task list (five orphans observed, one per connecting test).
    """
    path = tmp_path / "mcp.json"
    cfgs = {
        "fake": validate_entry(
            "fake",
            {
                "transport": "stdio",
                "command": FIXTURE,
            },
        )
    }
    save_mcp_servers(cfgs, path)
    mgr = McpManager(config_path=path)
    monkeypatch.setattr("agent_core.commands.mcp_cmd.get_manager", lambda: mgr)
    try:
        yield MCPCommand()
    finally:
        mgr.disconnect_all()


def run(cmd: MCPCommand, *args: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        cont = asyncio.run(cmd.execute(list(args), agent=None))  # type: ignore[arg-type]
    assert cont is True  # REPL must always continue after an mcp command
    return buf.getvalue()


class TestStatusAndConfig:
    def test_status_shows_configured_server(self, cmd: MCPCommand) -> None:
        out = run(cmd)
        assert "fake" in out and "stopped" in out and "stdio" in out

    def test_add_stdio_persists_argv(self, cmd: MCPCommand, tmp_path: Path) -> None:
        out = run(cmd, "add", "local2", "stdio", *FIXTURE)
        assert "'local2'" in out
        configs = cmd._manager.configured()
        assert "local2" in configs
        assert configs["local2"].command == FIXTURE

    def test_add_http_with_headers(self, cmd: MCPCommand) -> None:
        run(
            cmd,
            "add",
            "remote",
            "http",
            "https://example.com/mcp",
            "--header",
            "Authorization=secret:tok",
            "--timeout",
            "45",
        )
        cfg = cmd._manager.configured()["remote"]
        assert cfg.url == "https://example.com/mcp"
        assert cfg.headers["Authorization"] == "secret:tok"
        assert cfg.timeout_s == 45

    def test_remove_deletes_and_disconnects(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "remove", "fake")
        assert "removed" in out
        assert "fake" not in cmd._manager.configured()
        assert not cmd._manager.is_connected("fake")

    def test_bad_json_args_rejected_cleanly(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "call", "fake", "echo", "{not json")
        assert "[mcp] error" in out


class TestConnectCallFlow:
    def test_connect_then_call_roundtrip(self, cmd: MCPCommand) -> None:
        out = run(cmd, "connect", "fake")
        assert "connected" in out and "(3 tools)" in out
        out = run(cmd, "call", "fake", "add", '{"a": 19, "b": 23}')
        assert "42" in out

    def test_call_without_arguments_object(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "call", "fake", "echo", '{"text": "ping"}')
        assert "ping" in out

    def test_tools_listing(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "tools")
        assert "add" in out and "schema" in out

    def test_disconnect(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "disconnect", "all")
        assert "disconnected" in out
        assert not cmd._manager.is_connected("fake")

    def test_resources_read(self, cmd: MCPCommand) -> None:
        run(cmd, "connect", "fake")
        out = run(cmd, "resources", "fake")
        assert "fake://note" in out
        out = run(cmd, "read", "fake", "fake://note")
        assert "hello from fake resource" in out


class TestExposeToggle:
    def test_expose_on_off_persists(self, cmd: MCPCommand) -> None:
        run(cmd, "expose", "fake", "on")
        assert cmd._manager.configured()["fake"].expose_to_llm is True
        run(cmd, "expose", "fake", "off")
        assert cmd._manager.configured()["fake"].expose_to_llm is False

    def test_expose_requires_valid_state(self, cmd: MCPCommand) -> None:
        out = run(cmd, "expose", "fake", "maybe")
        assert "usage" in out

    def test_expose_unknown_server(self, cmd: MCPCommand) -> None:
        out = run(cmd, "expose", "ghost", "on")
        assert "no server named" in out


class TestUsageAndErrorPaths:
    """Every usage/error branch prints its guidance and keeps the REPL alive.

    Each branch is a place the human gets no help when they mistype a
    subcommand or flag, so the message must name the exact usage line.
    """

    def test_unknown_subcommand_names_it(self, cmd: MCPCommand) -> None:
        out = run(cmd, "bogus")
        assert "Unknown mcp subcommand 'bogus'" in out

    def test_status_with_no_servers_suggests_add(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mgr = McpManager(config_path=tmp_path / "empty_mcp.json")
        monkeypatch.setattr("agent_core.commands.mcp_cmd.get_manager", lambda: mgr)
        out = run(MCPCommand())
        assert "No MCP servers configured" in out

    def test_add_with_too_few_args_shows_usage(self, cmd: MCPCommand) -> None:
        out = run(cmd, "add", "onlyname")
        assert "usage: mcp add" in out
        assert "onlyname" not in cmd._manager.configured()

    def test_add_http_reads_env_and_header_flags(self, cmd: MCPCommand) -> None:
        run(
            cmd,
            "add",
            "remote2",
            "http",
            "https://e.example/mcp",
            "--env",
            "API_KEY=plainvalue",
            "--header",
            "X-Trace=t1",
        )
        cfg = cmd._manager.configured()["remote2"]
        assert cfg.env["API_KEY"] == "plainvalue"
        assert cfg.headers["X-Trace"] == "t1"

    def test_add_http_rejects_two_urls(self, cmd: MCPCommand) -> None:
        out = run(cmd, "add", "r2", "http", "https://a.example", "https://b.example")
        assert "usage: mcp add <name> http <url> [flags]" in out

    def test_remove_without_a_name_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp remove <name>" in run(cmd, "remove")

    def test_remove_unknown_server_reports_it(self, cmd: MCPCommand) -> None:
        assert "no server named 'ghost'" in run(cmd, "remove", "ghost")

    def test_connect_without_target_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp connect" in run(cmd, "connect")

    def test_connect_reports_a_failed_spawn(self, cmd: MCPCommand) -> None:
        run(cmd, "add", "bad", "stdio", "definitely-not-a-real-binary-xyz")
        out = run(cmd, "connect", "bad")
        assert "bad: FAILED" in out

    def test_disconnect_without_target_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp disconnect" in run(cmd, "disconnect")

    def test_disconnect_rejects_two_names(self, cmd: MCPCommand) -> None:
        assert "usage: mcp disconnect" in run(cmd, "disconnect", "a", "b")

    def test_tools_reports_a_disconnected_server(self, cmd: MCPCommand) -> None:
        out = run(cmd, "tools", "fake")
        assert "not connected" in out

    def test_call_without_tool_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp call" in run(cmd, "call", "fake")

    def test_call_rejects_a_non_object_json(self, cmd: MCPCommand) -> None:
        out = run(cmd, "call", "fake", "echo", "[1, 2]")
        assert "arguments JSON must be an object" in out

    def test_resources_without_server_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp resources" in run(cmd, "resources")

    def test_read_without_uri_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp read" in run(cmd, "read", "fake")

    def test_expose_without_name_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp expose" in run(cmd, "expose")

    def test_expose_help_flag_shows_usage(self, cmd: MCPCommand) -> None:
        assert "usage: mcp expose" in run(cmd, "expose", "-h")


class TestRegistryIntegration:
    def test_command_advertises_its_name_and_subcommands(
        self, cmd: MCPCommand
    ) -> None:
        assert cmd.name == "mcp"
        assert "|expose]" in cmd.help_text

    def test_command_registered_in_agent_registry(self) -> None:
        import agent

        registry = agent._build_registry()
        assert registry.get("mcp") is not None

    def test_singleton_manager_is_shared_with_dashboard_bridge(self) -> None:
        # The dashboard API must observe the same connections the REPL makes.
        from agent_core.mcp import manager as m

        assert get_manager() is m.get_manager()
