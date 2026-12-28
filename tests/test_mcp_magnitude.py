"""Tests for the Magnitude MCP server."""

from __future__ import annotations

from unittest.mock import patch


def _call_tool(name: str, arguments: dict) -> dict:
    """Send a tools/call message to the server and return the response."""
    from mcp_servers.magnitude import _handle

    msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    resp = _handle(msg)
    assert resp is not None
    return resp


def _text(resp: dict) -> str:
    """Extract the text content from a tools/call response."""
    return resp["result"]["content"][0]["text"]


def _is_error(resp: dict) -> bool:
    return resp["result"].get("isError", False)


def _fake_proc(stdout: str = "ok", stderr: str = "", returncode: int = 0):
    class _Proc:
        pass

    proc = _Proc()
    proc.stdout = stdout
    proc.stderr = stderr
    proc.returncode = returncode
    return proc


# -----------------------------------------------------------------------
# tools/list and initialize
# -----------------------------------------------------------------------


class TestProtocol:
    def test_initialize(self):
        from mcp_servers.magnitude import _handle

        resp = _handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert resp["result"]["protocolVersion"] == "2024-11-05"
        assert resp["result"]["serverInfo"]["name"] == "magnitude"
        assert "tools" in resp["result"]["capabilities"]

    def test_tools_list_names(self):
        from mcp_servers.magnitude import _handle

        resp = _handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in resp["result"]["tools"]]
        assert names == [
            "magnitude_status",
            "magnitude_hardware",
            "magnitude_devices",
            "magnitude_memory",
            "magnitude_models",
            "magnitude_hf_status",
            "magnitude_connections",
            "magnitude_docs_topics",
            "magnitude_docs",
        ]

    def test_no_mutating_commands_exposed(self):
        from mcp_servers.magnitude import TOOLS

        names = [t["name"] for t in TOOLS]
        forbidden = {
            "serve", "update", "app", "connect", "remove", "login",
            "logout", "set", "reset", "delete", "download", "run",
        }
        for name in names:
            tokens = set(name.split("_"))
            assert not tokens & forbidden, f"mutating command exposed: {name}"

    def test_unknown_method(self):
        from mcp_servers.magnitude import _handle

        resp = _handle({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
        assert resp["error"]["code"] == -32601

    def test_ping(self):
        from mcp_servers.magnitude import _handle

        resp = _handle({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert resp["result"] == {}


# -----------------------------------------------------------------------
# Read-only tools dispatch
# -----------------------------------------------------------------------


class TestStatus:
    def test_status(self):
        with patch("subprocess.run", return_value=_fake_proc("service ready")) as run:
            resp = _call_tool("magnitude_status", {})
            assert _text(resp) == "service ready"
            assert not _is_error(resp)
            assert run.call_args[0][0][-1] == "status"

    def test_cli_failure_is_error(self):
        with patch(
            "subprocess.run",
            return_value=_fake_proc("", "error: unknown option", 1),
        ):
            resp = _call_tool("magnitude_status", {})
            assert _is_error(resp)
            assert "unknown option" in _text(resp)


class TestHardware:
    def test_plain(self):
        with patch("subprocess.run", return_value=_fake_proc("hardware table")) as run:
            _call_tool("magnitude_hardware", {})
            assert run.call_args[0][0][-1] == "hardware"

    def test_json_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("{}")) as run:
            _call_tool("magnitude_hardware", {"json": True})
            assert run.call_args[0][0][-1] == "--json"


class TestDevices:
    def test_list(self):
        with patch("subprocess.run", return_value=_fake_proc("devices")) as run:
            _call_tool("magnitude_devices", {})
            assert run.call_args[0][0][-2:] == ["devices", "list"]

    def test_json_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("[]")) as run:
            _call_tool("magnitude_devices", {"json": True})
            assert run.call_args[0][0][-1] == "--json"


class TestMemory:
    def test_show(self):
        with patch("subprocess.run", return_value=_fake_proc("memory")) as run:
            _call_tool("magnitude_memory", {})
            assert run.call_args[0][0][-2:] == ["memory", "show"]

    def test_json_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("{}")) as run:
            _call_tool("magnitude_memory", {"json": True})
            assert run.call_args[0][0][-1] == "--json"


class TestModels:
    def test_plain(self):
        with patch("subprocess.run", return_value=_fake_proc("models")) as run:
            _call_tool("magnitude_models", {})
            assert run.call_args[0][0][-2:] == ["models", "list"]

    def test_all_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("models")) as run:
            _call_tool("magnitude_models", {"all": True})
            assert "--all" in run.call_args[0][0]

    def test_sort_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("models")) as run:
            _call_tool("magnitude_models", {"sort": "speed"})
            assert run.call_args[0][0][-2:] == ["--sort", "speed"]

    def test_invalid_sort_rejected(self):
        resp = _call_tool("magnitude_models", {"sort": "bogus"})
        assert _is_error(resp)
        assert "sort" in _text(resp)

    def test_json_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("{}")) as run:
            _call_tool("magnitude_models", {"json": True})
            assert run.call_args[0][0][-1] == "--json"


class TestHfStatus:
    def test_plain(self):
        with patch("subprocess.run", return_value=_fake_proc("signed in")) as run:
            _call_tool("magnitude_hf_status", {})
            assert run.call_args[0][0][-2:] == ["hf", "status"]

    def test_json_flag(self):
        with patch("subprocess.run", return_value=_fake_proc("{}")) as run:
            _call_tool("magnitude_hf_status", {"json": True})
            assert run.call_args[0][0][-1] == "--json"


class TestConnections:
    def test_list(self):
        with patch("subprocess.run", return_value=_fake_proc("connections")) as run:
            _call_tool("magnitude_connections", {})
            assert run.call_args[0][0][-2:] == ["connections", "list"]


class TestDocs:
    def test_topics(self):
        with patch("subprocess.run", return_value=_fake_proc("topics")) as run:
            _call_tool("magnitude_docs_topics", {})
            assert run.call_args[0][0][-1] == "docs"

    def test_topic_required(self):
        resp = _call_tool("magnitude_docs", {})
        assert _is_error(resp)
        assert "topic is required" in _text(resp)

    def test_topic_passed_through(self):
        with patch("subprocess.run", return_value=_fake_proc("docs")) as run:
            _call_tool("magnitude_docs", {"topic": "cli"})
            assert run.call_args[0][0][-2:] == ["docs", "cli"]


# -----------------------------------------------------------------------
# Error handling
# -----------------------------------------------------------------------


class TestErrors:
    def test_unknown_tool(self):
        resp = _call_tool("magnitude_nope", {})
        assert _is_error(resp)
        assert "Unknown tool" in _text(resp)

    def test_missing_cli(self):
        with patch.dict("os.environ", {"MAGNITUDE_CLI": "/nonexistent/magnitude.exe"}):
            resp = _call_tool("magnitude_status", {})
            assert _is_error(resp)
            assert "MAGNITUDE_CLI" in _text(resp)

    def test_timeout_is_error(self):
        import subprocess as _sp

        with patch(
            "subprocess.run",
            side_effect=_sp.TimeoutExpired(cmd="magnitude", timeout=120),
        ):
            resp = _call_tool("magnitude_status", {})
            assert _is_error(resp)
            assert "timed out" in _text(resp)

    def test_arguments_must_be_object(self):
        from mcp_servers.magnitude import _handle

        resp = _handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "magnitude_status", "arguments": "not-an-object"},
            }
        )
        assert resp["error"]["code"] == -32602

    def test_missing_tool_name(self):
        from mcp_servers.magnitude import _handle

        resp = _handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"arguments": {}},
            }
        )
        assert resp["error"]["code"] == -32602
