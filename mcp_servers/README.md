# MCP servers

Zero-dependency stdio MCP servers for Agent1. Each server is a single Python
file exposing read/write tools over newline-delimited JSON-RPC
(`initialize` → `notifications/initialized` → `tools/list` → `tools/call`).

| Server | Tools | Notes |
| --- | --- | --- |
| `calculator.py` | add, subtract, multiply, divide, calculate | Arithmetic only |
| `memory.py` | record_experience, search_experiences, … | Reads Agent1 memory sidecars |
| `sqlite_explorer.py` | query, schema, tables | Read-only SQLite inspection |
| `magnitude.py` | read-only Magnitude CLI tools | See below |

## magnitude.py

Exposes the read-only Magnitude CLI commands as MCP tools. **No mutating
commands are exposed** (no `serve`, `update`, `app`, `models pull/run/rm`,
`connections connect/remove`, `hf login/logout`, `devices set`,
`memory set/reset`, `completion`).

Tools: `magnitude_status`, `magnitude_hardware`, `magnitude_devices`,
`magnitude_memory`, `magnitude_models`, `magnitude_hf_status`,
`magnitude_connections`, `magnitude_docs_topics`, `magnitude_docs`.

CLI resolution order:

1. `MAGNITUDE_CLI` environment variable (full path to `magnitude.exe`)
2. `%LOCALAPPDATA%\Programs\Magnitude CLI\magnitude.exe`
3. `magnitude` on PATH

Each call is bounded by a 120 s timeout. The human-readable table output is
the default; `json=true` returns the machine-readable document (large for
`magnitude_models`).

Usage:

```sh
python mcp_servers/magnitude.py
```

Registered in `mcp.json` as `"magnitude"` (`expose_to_llm: true`,
`timeout_s: 120`).
