"""Perf command — lightweight command performance tracker for the REPL.

Usage:
    perf                  Show summary table of command timings
    perf --detail         Show every individual execution with timestamps
    perf --reset          Clear all collected stats
    perf --html           Export as self-contained HTML dashboard
"""

import json
import logging
import os
from datetime import datetime as _datetime

from agent_core.constants import CHAT_HISTORY_JSON_PATH

from .base import Command

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent import Agent

logger = logging.getLogger(__name__)


def _prompt_cache_stats() -> dict[str, Any]:
    """Return prompt-cache stats (overall + per command), or empty on failure."""
    try:
        from agent_core.llm.prompt_cache import get_prompt_cache_stats

        return get_prompt_cache_stats()
    except Exception:
        logger.debug("prompt cache stats unavailable", exc_info=True)
        return {}


def _reset_prompt_cache_stats() -> None:
    try:
        from agent_core.llm.prompt_cache import get_prompt_cache

        get_prompt_cache().reset_stats()
    except Exception:
        logger.debug("prompt cache stats reset failed", exc_info=True)


def _agent_workspace(agent: Any) -> tuple[str | None, int | None]:
    """Return the agent's effective workspace dir and its context window.

    Both are best-effort: ``None`` when the agent exposes no accessor (test
    doubles, minimal harnesses) or when the provider has no known limit.
    """
    workspace: str | None = None
    accessor = getattr(agent, "_effective_ws_dir", None)
    if callable(accessor):
        try:
            workspace = str(accessor())
        except Exception:
            workspace = None
    window: int | None = None
    try:
        from agent_core.llm.context_budget import provider_context_limit

        provider = getattr(getattr(agent, "llm", None), "_provider", None)
        window = provider_context_limit(provider)
    except Exception:
        window = None
    return workspace, window


def _skill_index_stats(
    workspace: str | None = None,
    context_window: int | None = None,
) -> dict[str, Any]:
    """Return the always-resident skill index cost + usage counters.

    Empty dict when the workspace is unknown or the measurement fails — the
    perf view must never break because a skills/ directory is unreadable.
    """
    if not workspace:
        return {}
    try:
        from agent_core.skills import (
            skill_usage_stats_compact,
            workspace_index_budget,
        )

        stats = workspace_index_budget(workspace, context_window=context_window)
        if not stats:
            return {}
        stats["usage"] = skill_usage_stats_compact()
        return stats
    except Exception:
        logger.debug("skill index stats unavailable", exc_info=True)
        return {}


def _reset_skill_usage_stats() -> None:
    try:
        from agent_core.skills import reset_skill_usage_stats

        reset_skill_usage_stats()
    except Exception:
        logger.debug("skill usage stats reset failed", exc_info=True)

#: Command-timing history in the same state dir as ``CHAT_HISTORY_JSON_PATH``
#: (B5): loaded at first use and written back after every record, so timings
#: survive a restart.  Atomic tmp + os.replace, bounded to the newest
#: ``_PERF_HISTORY_MAX`` records; read/write failures are logged at debug and
#: otherwise ignored (a broken state dir must not break a command).
PERF_HISTORY_JSON_PATH = os.path.join(
    os.path.dirname(CHAT_HISTORY_JSON_PATH),
    "perf_history.json",
)
_PERF_HISTORY_MAX = 1000


class PerfTracker:
    """Command timing collector — memory first, then persisted to disk.

    No threads, no SQLite, no deps: records load lazily from
    ``PERF_HISTORY_JSON_PATH`` on first use and are written back (atomic
    tmp + ``os.replace``) after every :meth:`record`, bounded to the newest
    ``_PERF_HISTORY_MAX`` entries.  Read/write failures log at debug and
    never raise; with no file present the behaviour is exactly the old
    in-memory-only tracker.
    """

    _records: list[dict[str, Any]] = []
    _loaded = False

    @classmethod
    def _ensure_loaded(cls) -> None:
        """Load persisted records once (first use); never raises."""
        if cls._loaded:
            return
        cls._loaded = True  # only ever retry by calling reset()/reload
        try:
            with open(PERF_HISTORY_JSON_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                cls._records = [
                    r for r in data[-_PERF_HISTORY_MAX:] if isinstance(r, dict)
                ]
        except FileNotFoundError:
            pass
        except (OSError, ValueError):  # corrupt/partial JSON, IO errors
            logger.debug("perf history load failed (starting empty)", exc_info=True)

    @classmethod
    def _save(cls) -> None:
        """Persist records atomically, bounded; never raises."""
        try:
            payload = json.dumps(cls._records[-_PERF_HISTORY_MAX:])
            tmp_path = PERF_HISTORY_JSON_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, PERF_HISTORY_JSON_PATH)
        except (OSError, TypeError, ValueError):
            logger.debug("perf history save failed (no-op)", exc_info=True)

    @classmethod
    def record(cls, command: str, elapsed_s: float, input_text: str = "") -> None:
        cls._ensure_loaded()
        cls._records.append(
            {
                "command": command,
                "elapsed_s": round(elapsed_s, 3),
                "input_len": len(input_text),
                "timestamp": _datetime.now().isoformat(timespec="seconds"),
            }
        )
        cls._save()

    @classmethod
    def summary(cls) -> list[dict[str, Any]]:
        """Aggregate by command name, return sorted by total time descending."""
        cls._ensure_loaded()
        by_cmd: dict[str, list[float]] = {}
        for r in cls._records:
            by_cmd.setdefault(r["command"], []).append(r["elapsed_s"])
        result = []
        for cmd, times in sorted(by_cmd.items(), key=lambda x: -sum(x[1])):
            result.append(
                {
                    "command": cmd,
                    "calls": len(times),
                    "total": f"{sum(times):.1f}s",
                    "avg": f"{sum(times) / len(times):.1f}s",
                    "max": f"{max(times):.1f}s",
                    "last": f"{times[-1]:.1f}s",
                }
            )
        return result

    @classmethod
    def detail(cls) -> list[dict[str, Any]]:
        cls._ensure_loaded()
        return cls._records

    @classmethod
    def reset(cls) -> None:
        cls._ensure_loaded()
        cls._records.clear()
        cls._save()
        _reset_prompt_cache_stats()


class PerfCommand(Command):
    """Show or reset performance statistics from the current session."""

    @property
    def name(self) -> str:
        return "perf"

    @property
    def help_text(self) -> str:
        return "perf [--detail|--reset|--html] - Command performance dashboard"

    @staticmethod
    def _print_prompt_cache() -> None:
        data = _prompt_cache_stats()
        overall = (data.get("overall") or {}) if isinstance(data, dict) else {}
        by_cmd = (data.get("by_command") or {}) if isinstance(data, dict) else {}
        hits = int(overall.get("hits", 0) or 0)
        misses = int(overall.get("misses", 0) or 0)
        total = int(overall.get("total_lookups", 0) or 0)
        hit_rate = overall.get("hit_rate_pct", 0.0)
        print("  Prompt cache (templates):")
        print(
            f"    Overall: {hits} hits / {misses} misses  "
            f"({total} lookups, {hit_rate}% hit rate)"
        )
        if by_cmd:
            print(
                f"    {'command':<14} {'hits':>6} {'misses':>8} "
                f"{'lookups':>9} {'hit %':>8}"
            )
            print(f"    {'─' * 49}")
            for cmd, st in by_cmd.items():
                print(
                    f"    {cmd:<14} {int(st.get('hits', 0)):>6} "
                    f"{int(st.get('misses', 0)):>8} "
                    f"{int(st.get('total_lookups', 0)):>9} "
                    f"{st.get('hit_rate_pct', 0.0):>7}%"
                )
        else:
            print("    Per-command: no attributed template lookups yet.")
        print()

    @staticmethod
    def _print_skill_index(
        workspace: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Report the always-resident skill index cost and its load rate.

        The index is in EVERY system prompt while the bodies are only read on
        demand (``read_skill``), so this is the per-turn tax of a growing
        ``skills/`` directory, plus how often an advertised skill is loaded.
        """
        stats = _skill_index_stats(workspace, context_window)
        if not stats:
            return
        usage = stats.get("usage") or {}
        pct = stats.get("pct_of_window")
        print("  Skill index (always resident):")
        print(
            f"    {stats.get('listed', 0)}/{stats.get('skills', 0)} listed  "
            f"{stats.get('chars', 0)} chars  ~{stats.get('tokens', 0)} tokens"
            + (f"  ({pct}% of window)" if pct is not None else "")
        )
        overflow = (
            f"YES ({stats.get('omitted', 0)} omitted)"
            if stats.get("overflow")
            else "no"
        )
        print(
            f"    budget {stats.get('budget_chars', 0)} chars  "
            f"descriptions {stats.get('description_share_pct', 0.0)}%  "
            f"overflow: {overflow}"
        )
        print(
            f"    usage: {usage.get('total_loaded', 0)} loads / "
            f"{usage.get('total_advertised', 0)} advertisements"
            + (
                f", {usage['advertised_unloaded']} advertised-never-loaded"
                if usage.get("advertised_unloaded")
                else ""
            )
        )
        hist = usage.get("load_rate_hist") or {}
        if hist:
            parts = [
                f"{k}% x{v}"
                for k, v in hist.items()
                if k != "never-advertised"
            ]
            if hist.get("never-advertised"):
                parts.append(f"never-advertised x{hist['never-advertised']}")
            print("    load rate: " + ", ".join(parts))
        print()

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        if "--reset" in args:
            PerfTracker.reset()
            _reset_skill_usage_stats()
            print("  Performance and prompt-cache stats cleared.")
            return True

        workspace, window = _agent_workspace(agent)

        if "--detail" in args:
            records = PerfTracker.detail()
            if not records:
                print("  No commands executed yet.")
                self._print_prompt_cache()
                self._print_skill_index(workspace, window)
                return True
            print(f"\n  Execution log ({len(records)} entries):\n")
            for r in records:
                ts = (
                    r["timestamp"].split("T")[-1]
                    if "T" in r["timestamp"]
                    else r["timestamp"]
                )
                print(
                    f"  {ts}  {r['command']:<12} "
                    f"{r['elapsed_s']:>8.1f}s  ({r['input_len']} chars)"
                )
            print()
            self._print_prompt_cache()
            self._print_skill_index(workspace, window)
            return True

        if "--html" in args:
            html = self._build_html(
                PerfTracker.summary(), PerfTracker.detail(), _prompt_cache_stats()
            )
            path = "performance_dashboard.html"
            with open(path, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"  Dashboard exported to {path}")
            return True

        summary = PerfTracker.summary()
        if not summary:
            print("  No commands executed yet.")
            self._print_prompt_cache()
            self._print_skill_index(workspace, window)
            return True

        total_calls = sum(s["calls"] for s in summary)
        total_time = sum(float(s["total"].rstrip("s")) for s in summary)
        records = PerfTracker.detail()
        total_input = sum(r["input_len"] for r in records)
        llm_est = len(
            [
                r
                for r in records
                if r["command"]
                not in ("read", "write", "search", "clear", "model", "cleanup")
            ]
        )

        print(
            f"\n  Commands: {total_calls}  |  Runtime: {total_time:.1f}s "
            f" |  Input: {total_input} chars  |  LLM calls: ~{llm_est}"
        )
        print(f"  {'─' * 72}")
        print(
            f"  {'command':<12} {'calls':>6} {'total':>8} "
            f"{'avg':>8} {'max':>8} {'last':>8}"
        )
        print(f"  {'─' * 72}")
        for s in summary:
            print(
                f"  {s['command']:<12} {s['calls']:>6} {s['total']:>8} "
                f"{s['avg']:>8} {s['max']:>8} {s['last']:>8}"
            )
        print()
        self._print_prompt_cache()
        self._print_skill_index(workspace, window)

        return True

    def _build_html(
        self,
        summary: list[dict[str, Any]],
        detail: list[dict[str, Any]],
        cache_stats: dict[str, Any] | None = None,
    ) -> str:
        rows = "\n".join(
            f"<tr><td>{s['command']}</td><td>{s['calls']}</td><td>{s['total']}</td><td>{s['avg']}</td><td>{s['max']}</td><td>{s['last']}</td></tr>"
            for s in summary
        )
        detail_rows = "\n".join(
            f"<tr><td>{r['timestamp']}</td><td>{r['command']}</td><td>{r['elapsed_s']}s</td></tr>"
            for r in detail[:100]
        )
        total_calls = sum(s["calls"] for s in summary)
        total_time = sum(float(s["total"].rstrip("s")) for s in summary)

        cache_stats = cache_stats or {}
        overall = cache_stats.get("overall") or {}
        by_cmd = cache_stats.get("by_command") or {}
        cache_hits = int(overall.get("hits", 0) or 0)
        cache_misses = int(overall.get("misses", 0) or 0)
        cache_lookups = int(overall.get("total_lookups", 0) or 0)
        cache_hit_rate = overall.get("hit_rate_pct", 0.0)
        cache_rows = "\n".join(
            f"<tr><td>{cmd}</td><td>{int(st.get('hits', 0))}</td>"
            f"<td>{int(st.get('misses', 0))}</td>"
            f"<td>{int(st.get('total_lookups', 0))}</td>"
            f"<td>{st.get('hit_rate_pct', 0.0)}%</td></tr>"
            for cmd, st in by_cmd.items()
        )
        if not cache_rows:
            cache_rows = (
                '<tr><td colspan="5" style="color:var(--text-muted);">'
                "No attributed template lookups yet.</td></tr>"
            )

        return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<title>Agent1 Performance Dashboard</title>
<link rel="icon" type="image/x-icon" href="static/favicon.png">
<link rel="stylesheet" href="static/theme.css">
</head>
<body>
<div class="app-container">
    <div class="header">
        <div style="display:flex;align-items:center;gap:8px;">
            <img src="static/favicon.png" \
alt="Agent1 Logo" style="width:32px;height:32px;">
            <h6 class="fw-semibold mb-0" \
style="display:inline-block;\
background:linear-gradient(135deg,var(--gradient-start),var(--gradient-end));\
-webkit-background-clip:text;background-clip:text;color:transparent;font-size:24px;\
">AGENT1</h6>
            <span \
style="font-size:12px;color:var(--text-muted);margin-left:8px;">Performance \
Dashboard</span>
            <button type="button" class="theme-toggle"
                onclick="toggleTheme()" id="themeToggle"
                aria-label="Toggle Light/Dark Theme"></button>
        </div>
    </div>

    <div class="panel" style="position:static;margin:0 0 12px 0;min-width:0;">
        <div class="panel-header">
            <h6 class="fw-semibold mb-0">Command Summary</h6>
        </div>
        <div class="panel-content">
            <div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:12px;">
                <div \
style="flex:1;min-width:160px;background:var(--input-bg);border-radius:12px;\
padding:14px;border:1px solid var(--border);text-align:center;">
                    <div \
style="font-size:28px;color:var(--accent);line-height:1;margin-bottom:6px;" \
class="icon-cpu"></div>
                    <div style="font-size:22px;font-weight:700;">{total_calls}</div>
                    <div style="font-size:11px;color:var(--text-muted);">Commands</div>
                </div>
                <div \
style="flex:1;min-width:160px;background:var(--input-bg);border-radius:12px;\
padding:14px;border:1px solid var(--border);text-align:center;">
                    <div \
style="font-size:28px;color:var(--warning);line-height:1;margin-bottom:6px;" \
class="icon-clock"></div>
                    <div style="font-size:22px;font-weight:700;">{total_time:.1f}s</div>
                    <div style="font-size:11px;color:var(--text-muted);">Runtime</div>
                </div>
                <div \
style="flex:1;min-width:160px;background:var(--input-bg);border-radius:12px;\
padding:14px;border:1px solid var(--border);text-align:center;">
                    <div \
style="font-size:28px;color:var(--success);line-height:1;margin-bottom:6px;" \
class="icon-chart"></div>
                    <div style="font-size:22px;font-weight:700;">{len(summary)}</div>
                    <div \
style="font-size:11px;color:var(--text-muted);">Command Types</div>
                </div>
                <div \
style="flex:1;min-width:160px;background:var(--input-bg);border-radius:12px;\
padding:14px;border:1px solid var(--border);text-align:center;">
                    <div \
style="font-size:28px;color:var(--accent);line-height:1;margin-bottom:6px;" \
class="icon-cache"></div>
                    <div style="font-size:22px;font-weight:700;">{cache_hit_rate}%</div>
                    <div \
style="font-size:11px;color:var(--text-muted);">Prompt Cache Hit</div>
                </div>
            </div>
            <table class="issues-table">
                <thead><tr><th>Command</th><th>Calls</th><th>Total</th><th>Avg</th><th>Max</th><th>Last</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>
    </div>

    <div class="panel" style="position:static;margin:0 0 12px 0;min-width:0;">
        <div class="panel-header">
            <h6 class="fw-semibold mb-0">Prompt Cache (templates)</h6>
        </div>
        <div class="panel-content">
            <p style="margin:0 0 10px 0;color:var(--text-muted);font-size:13px;">
                Overall: {cache_hits} hits / {cache_misses} misses
                ({cache_lookups} lookups, {cache_hit_rate}% hit rate)
            </p>
            <table class="issues-table">
                <thead><tr><th>Command</th><th>Hits</th><th>Misses</th>
                <th>Lookups</th><th>Hit %</th></tr></thead>
                <tbody>{cache_rows}</tbody>
            </table>
        </div>
    </div>

    <div class="panel" style="position:static;margin:0 0 12px 0;min-width:0;">
        <div class="panel-header">
            <h6 class="fw-semibold mb-0">Execution Log (last 100)</h6>
        </div>
        <div class="panel-content">
            <table class="issues-table">
                <thead><tr><th>Time</th><th>Command</th><th>Elapsed</th></tr></thead>
                <tbody>{detail_rows}</tbody>
            </table>
        </div>
    </div>

    <footer class="footer">
        <div \
style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;\
gap:8px;">
            <div>
                <span>Developed by Holger K. Pedersen</span>
                <a href="https://github.com/holgerkpedersen/Agent1" \
target="_blank" rel="noopener"
                    title="Holger K. Pedersen - \
Agent1" class="ms-1"><span id="ghIcon"></span></a>
            </div>
            <div>
                <span>UI/UX reshaped with care by <a href="https://2tinteractive.com" \
target="_blank" rel="noopener" \
style="color:var(--accent);text-decoration:none;">2tinteractive.com - The Spatial \
Digital Agency</a> (<a href="https://github.com/LebToki" target="_blank" \
rel="noopener" style="color:var(--accent);text-decoration:none;">Tarek \
Tarabichi</a>)</span>
            </div>
        </div>
    </footer>
</div>
<script src="static/assets/agent1-icons.js"></script>
<script>
let currentTheme = localStorage.getItem('agent1_theme') || 'dark';
document.documentElement.setAttribute('data-theme', currentTheme);
document.getElementById('themeToggle').innerHTML = iconify(currentTheme \
=== 'dark' ? 'solar:moon-bold' : 'solar:sun-bold', 18);
document.querySelector('.icon-cpu').innerHTML = iconify('tabler:cpu', 28);
document.querySelector('.icon-clock').innerHTML \
= iconify('solar:clock-circle-bold', 28);
document.querySelector('.icon-chart').innerHTML = iconify('solar:chart-2-bold', 28);
var cacheIcon = document.querySelector('.icon-cache');
if (cacheIcon) cacheIcon.innerHTML = iconify('solar:database-bold', 28);
document.getElementById('ghIcon').innerHTML = iconify('mdi:github', 18);
function toggleTheme() {{
    currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', currentTheme);
    localStorage.setItem('agent1_theme', currentTheme);
    document.getElementById('themeToggle').innerHTML = \
iconify(currentTheme === 'dark' ? 'solar:moon-bold' : 'solar:sun-bold', 18);
}}
</script>
</body>
</html>"""
