"""Magnitude MCP server over stdio.

Exposes the read-only Magnitude CLI commands (status, hardware, devices,
memory, models, Hugging Face sign-in status, harness connections, docs) as
MCP tools, compatible with Agent1's MCP client (StdioTransport + McpClient).

Usage:
    python mcp_servers/magnitude.py

Zero external dependencies — stdlib only.

Safety: this server exposes READ-ONLY commands only. No mutating commands
(serve, update, app, models download/run/delete, connections connect/remove,
hf login/logout, devices set, memory set/reset, completion) are exposed.

The CLI path is resolved, in order:
    1. MAGNITUDE_CLI environment variable (full path to magnitude.exe)
    2. <LOCALAPPDATA>/Programs/Magnitude CLI/magnitude.exe (Windows)
    3. `magnitude` on PATH
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import Any

# ---------------------------------------------------------------------------
# JSON-RPC helpers (inlined to keep this zero-dependency)
# ---------------------------------------------------------------------------

REQUEST_ID_COUNTER = 0


def _next_id() -> int:
    global REQUEST_ID_COUNTER
    REQUEST_ID_COUNTER += 1
    return REQUEST_ID_COUNTER


def _parse_message(raw: str) -> dict[str, Any]:
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("not a JSON object")
    return msg


def _make_response(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _make_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _write(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# MCP protocol constants
# ---------------------------------------------------------------------------

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32603

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "magnitude", "version": "1.0"}
SERVER_CAPABILITIES: dict[str, Any] = {"tools": {}}

# ---------------------------------------------------------------------------
# CLI resolution and invocation
# ---------------------------------------------------------------------------

CLI_TIMEOUT_SECONDS = 120


def _resolve_cli() -> str:
    """Locate the magnitude CLI executable."""
    env_path = os.environ.get("MAGNITUDE_CLI")
    if env_path:
        if os.path.isfile(env_path):
            return env_path
        raise ValueError(f"MAGNITUDE_CLI points at a missing file: {env_path}")

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidate = os.path.join(
            local_app_data, "Programs", "Magnitude CLI", "magnitude.exe"
        )
        if os.path.isfile(candidate):
            return candidate

    on_path = shutil.which("magnitude")
    if on_path:
        return on_path

    raise ValueError(
        "Magnitude CLI not found. Install it via the Magnitude app or set "
        "MAGNITUDE_CLI to the full path of magnitude.exe"
    )


def _run_cli(args: list[str]) -> str:
    """Run a read-only Magnitude CLI command and return its stdout.

    Raises ValueError on failure (non-zero exit, timeout, or missing CLI).
    """
    cli = _resolve_cli()
    try:
        proc = subprocess.run(
            [cli, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CLI_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"magnitude {' '.join(args)} timed out after "
            f"{CLI_TIMEOUT_SECONDS}s"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not run magnitude CLI: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(
            f"magnitude {' '.join(args)} failed (exit {proc.returncode}): "
            f"{detail}"
        )

    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "magnitude_status",
        "description": (
            "Show the Magnitude service status: runtime, owner, tray, "
            "address, version, and the active model."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "magnitude_hardware",
        "description": (
            "Show hardware and memory available to local inference. "
            "Set json=true for a machine-readable JSON document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "description": "Print machine-readable JSON instead of the table",
                },
            },
        },
    },
    {
        "name": "magnitude_devices",
        "description": (
            "List detected devices with their memory and whether each is active. "
            "Set json=true for a machine-readable JSON document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "description": "Print machine-readable JSON instead of the table",
                },
            },
        },
    },
    {
        "name": "magnitude_memory",
        "description": (
            "Show active RAM and VRAM limits alongside physical capacity. "
            "Set json=true for a machine-readable JSON document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "description": "Print machine-readable JSON instead of the table",
                },
            },
        },
    },
    {
        "name": "magnitude_models",
        "description": (
            "List models on this computer with quant, speed, context, source, and "
            "status. Set all=true to also list models that can't run and hidden "
            "models; set sort='name'|'speed'|'size' to sort; set json=true for a "
            "machine-readable JSON document (large)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "all": {
                    "type": "boolean",
                    "description": "Also list models that can't run and hidden models",
                },
                "sort": {
                    "type": "string",
                    "enum": ["name", "speed", "size"],
                    "description": "Sort models by name, speed, or size",
                },
                "json": {
                    "type": "boolean",
                    "description": "Print machine-readable JSON instead of the table",
                },
            },
        },
    },
    {
        "name": "magnitude_hf_status",
        "description": (
            "Show which Hugging Face account Magnitude is signed in to. "
            "Set json=true for a machine-readable JSON document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "description": "Print machine-readable JSON instead of the table",
                },
            },
        },
    },
    {
        "name": "magnitude_connections",
        "description": (
            "List supported agent harnesses and their Magnitude status."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "magnitude_docs_topics",
        "description": (
            "List the bundled documentation topics available via magnitude_docs."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "magnitude_docs",
        "description": (
            "Read bundled documentation for Magnitude. Pass a topic-id from "
            "magnitude_docs_topics (e.g. 'cli', 'headless', 'remote-access')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Documentation topic ID",
                },
            },
            "required": ["topic"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

_SORT_VALUES = {"name", "speed", "size"}


def _execute_tool(name: str, args: dict[str, Any]) -> str:
    """Run a tool and return the result as a string."""
    if name == "magnitude_status":
        return _run_cli(["status"])

    if name == "magnitude_hardware":
        cli_args = ["hardware"]
        if args.get("json"):
            cli_args.append("--json")
        return _run_cli(cli_args)

    if name == "magnitude_devices":
        cli_args = ["devices", "list"]
        if args.get("json"):
            cli_args.append("--json")
        return _run_cli(cli_args)

    if name == "magnitude_memory":
        cli_args = ["memory", "show"]
        if args.get("json"):
            cli_args.append("--json")
        return _run_cli(cli_args)

    if name == "magnitude_models":
        cli_args = ["models", "list"]
        if args.get("all"):
            cli_args.append("--all")
        sort = args.get("sort")
        if sort is not None:
            if not isinstance(sort, str) or sort not in _SORT_VALUES:
                raise ValueError(
                    f"sort must be one of {sorted(_SORT_VALUES)}, got {sort!r}"
                )
            cli_args.extend(["--sort", sort])
        if args.get("json"):
            cli_args.append("--json")
        return _run_cli(cli_args)

    if name == "magnitude_hf_status":
        cli_args = ["hf", "status"]
        if args.get("json"):
            cli_args.append("--json")
        return _run_cli(cli_args)

    if name == "magnitude_connections":
        return _run_cli(["connections", "list"])

    if name == "magnitude_docs_topics":
        return _run_cli(["docs"])

    if name == "magnitude_docs":
        topic = args.get("topic")
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("topic is required")
        return _run_cli(["docs", topic.strip()])

    raise ValueError(f"Unknown tool: {name}")


# ---------------------------------------------------------------------------
# Message routing
# ---------------------------------------------------------------------------


def _handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Route a JSON-RPC message; return a response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params", {})

    # Notifications have no id — no response expected
    if method == "notifications/initialized":
        return None

    # ---- initialize ----
    if method == "initialize":
        return _make_response(
            req_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": SERVER_CAPABILITIES,
                "serverInfo": SERVER_INFO,
            },
        )

    # ---- ping ----
    if method == "ping":
        return _make_response(req_id, {})

    # ---- tools/list ----
    if method == "tools/list":
        return _make_response(req_id, {"tools": TOOLS})

    # ---- tools/call ----
    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(tool_name, str):
            return _make_error(req_id, -32602, "missing tool name")
        if not isinstance(arguments, dict):
            return _make_error(req_id, -32602, "arguments must be an object")
        try:
            text = _execute_tool(tool_name, arguments)
            return _make_response(
                req_id,
                {
                    "content": [{"type": "text", "text": text}],
                    "isError": False,
                },
            )
        except (KeyError, ValueError, TypeError, SyntaxError) as exc:
            return _make_response(
                req_id,
                {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            )

    # ---- unknown method ----
    if req_id is not None:
        return _make_error(req_id, METHOD_NOT_FOUND, f"Unknown method: {method}")

    return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Read newline-delimited JSON-RPC from stdin, write responses to stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = _parse_message(line)
        except (json.JSONDecodeError, ValueError) as exc:
            _write(_make_error(None, PARSE_ERROR, f"Parse error: {exc}"))
            continue
        response = _handle(msg)
        if response is not None:
            _write(response)


if __name__ == "__main__":
    main()
