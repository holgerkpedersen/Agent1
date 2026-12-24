"""Dashboard API exposing monitoring metrics and alerts over HTTP."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from . import seams
from .metrics_collector import MetricsCollector
from .types import AlertEvent, AlertRule

logger = logging.getLogger(__name__)

#: Client side of a connection that died under us. Normal browser lifecycle
#: (tab closed, page reloaded, fetch aborted) - never a server fault.
_CLIENT_DISCONNECT_ERRORS = (
    ConnectionAbortedError,
    BrokenPipeError,
    ConnectionResetError,
)


class _QuietSocketserver:
    """``handle_error`` for disconnects raised *before* the handler runs.

    ``BaseHTTPRequestHandler`` guards its own writes, but a client that vanishes
    between connect and request costs us a traceback from base
    ``socketserver``: ``handle_one_request`` reads the request line from
    ``rfile`` and on Windows an aborted connection surfaces there as
    ``ConnectionAbortedError: [WinError 10053]`` - raised in the server's
    thread, *outside* any handler code, so no ``try`` in this module can see
    it. ``socketserver`` prints it to stderr for a routine reload.
    """

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exception()
        if isinstance(exc, _CLIENT_DISCONNECT_ERRORS):
            # Expected: the peer is gone, so there is nothing to report and
            # nobody to answer.
            return
        super().handle_error(request, client_address)  # type: ignore[misc]


class _QuietThreadingHTTPServer(_QuietSocketserver, ThreadingHTTPServer):
    """Threading server that ignores connections aborted by the client."""


def _quiet_server_class(base: type) -> type:
    """Return a server class wearing :class:`_QuietSocketserver`'s behaviour.

    Callers that pass their own server class (tests, other transports) keep it -
    only ``handle_error`` is overridden - so this stays a drop-in.
    """
    if getattr(base, "_client_disconnect_is_quiet", False):
        return base
    return type(
        f"Quiet{base.__name__}",
        (_QuietSocketserver, base),
        {"_client_disconnect_is_quiet": True},
    )


class DashboardAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving monitoring dashboard endpoints."""

    _collector: Optional[MetricsCollector] = None
    _alert_rules: List[AlertRule] = []
    _evaluate_alerts: Optional[Callable[[List[AlertRule]], List[AlertEvent]]] = None
    #: Optional pre-request hook (e.g. tailing a shared metrics event file so
    #: cross-process activity shows up). Called before every API dispatch.
    _refresh: Optional[Callable[[MetricsCollector], None]] = None
    _base_dir: str = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    #: Seam warnings are DE-DUPLICATED by ``.seams.warn_once``: most endpoints
    #: here are polled (the dashboard refreshes every few seconds), so logging
    #: every occurrence of a persistently broken optional seam would bury the
    #: rest of the log.  A seam warns on its first failure, and a later success
    #: clears the latch so a recovered-then-broken seam is reported again.

    #: Access-log paths that are polled by the pages every few seconds. The
    #: default BaseHTTPRequestHandler logging would flood the terminal with a
    #: "GET ... 200" line per poll (the chat page polls /api/steering every 3s
    #: while it is open), burying real events. Everything else still logs.
    _SILENT_LOG_PREFIXES = ("/api/steering",)

    def log_message(self, format: str, *args: Any) -> None:
        """Log request lines except for the high-frequency page polls."""
        try:
            path = str(args[1]) if len(args) >= 2 else ""
        except Exception:
            path = ""
        if any(path.startswith(p) for p in self._SILENT_LOG_PREFIXES):
            return
        super().log_message(format, *args)

    def do_GET(self) -> None:
        try:
            self._do_get()
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _do_get(self) -> None:
        self._maybe_refresh()
        parsed_path = urlparse(self.path)
        path = parsed_path.path
        params = parse_qs(parsed_path.query)
        if path in ("/", "/index.html"):
            self._send_html_page()
        elif path == "/mcp":
            self._send_mcp_page()
        elif path == "/autonomous" or path == "/autonomous.html":
            self._send_autonomous_page()
        elif path == "/chat" or path == "/chat.html":
            self._send_chat_page()
        elif path == "/api/chat/history":
            self._send_json(self._chat_history())
        elif path == "/api/chat/commands":
            self._send_json(self._chat_commands())
        elif path == "/api/chat/models":
            self._send_json(self._chat_models(params))
        elif path == "/api/autonomous/status":
            self._send_json(self._autonomous_status())
        elif path == "/api/steering":
            # Non-blocking probe of the mid-run steering inbox (see
            # agent_core.steering): ``?drain=1`` empties it, plain GET counts.
            self._send_json(self._steering_state(params))
        elif path == "/api/snapshot":
            self._send_json(self._snapshot())
        elif path == "/api/counters":
            self._send_json(self._counters())
        elif path == "/api/gauges":
            self._send_json(self._gauges())
        elif path == "/api/histograms":
            self._send_json(self._histogram(params))
        elif path == "/api/tokens":
            self._send_json(self._tokens())
        elif path == "/api/prompt_cache":
            self._send_json(self._prompt_cache())
        elif path == "/api/alerts":
            self._send_json(self._alerts())
        elif path == "/api/log":
            self._send_json(self._log())
        elif path == "/api/mcp/state":
            self._send_json(self._mcp_state())
        elif path == "/api/mcp/tools":
            self._send_json(self._mcp_tools(params))
        elif path.startswith("/static/"):
            self._send_static(path)
        else:
            self.send_error(404, "Not found")

    # -- MCP endpoints -----------------------------------------------------
    #
    # Safety contract for everything under /mcp* :
    # - the server binds localhost ONLY (see DashboardAPIServer.start);
    # - POST is accepted solely for connect/disconnect/call on ALREADY
    #   configured servers - there is NO endpoint that can read or write
    #   mcp.json, so a browser can never alter configuration;
    # - cross-origin POSTs are rejected (CSRF guard) before any work.

    _MCP_POST_PATHS = ("/api/mcp/connect", "/api/mcp/disconnect", "/api/mcp/call")
    #: Mid-run steering.  A POST here only ENQUEUES text for the running turn
    #: (see agent_core.steering) - it never runs a tool by itself.
    _STEERING_POST_PATHS = ("/api/steering",)
    #: Alternate-chat endpoints.  The service behind them runs the REPL's own
    #: turn pipeline, so a message CAN execute tools — see chat_api.
    _CHAT_POST_PATHS = (
        "/api/chat/send", "/api/chat/reset", "/api/chat/models/select",
        "/api/chat/stream",
    )
    _MCP_MAX_BODY = 64 * 1024
    #: Wired by DashboardAPIServer.configure(chat=...).  Unset (None) means the
    #: dashboard was started metrics-only, and the chat endpoints answer 503.
    _chat: Optional[Any] = None

    def _post_guard_ok(self, label: str) -> bool:
        """CSRF / DNS-rebinding guard shared by every POST endpoint.

        The dashboard binds localhost only, so both the Origin (browser
        requests) and the Host header must name a loopback host EXACTLY -
        "http://localhost.evil.com" must not slip through a prefix match.
        """
        origin = self.headers.get("Origin", "")
        if origin:
            try:
                ohost = urlparse(origin).hostname or ""
            except ValueError:
                ohost = ""
            if ohost not in ("localhost", "127.0.0.1", "::1"):
                self._reject_post(403, f"Cross-origin {label} calls are not allowed")
                return False
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]")
        if host and host not in ("localhost", "127.0.0.1", "::1"):
            self._reject_post(403, "Host header is not loopback")
            return False
        return True

    def _reject_post(self, status: int, message: str) -> None:
        """Answer a rejected POST without leaving its body unread.

        Answering while the request body is still in flight leaves unread
        bytes on the socket, and on Windows the abort that follows can reach
        the client BEFORE the error response does (WinError 10053 in urllib).
        Drain (bounded) and close explicitly, exactly like the 413 path in
        :meth:`_read_json_body`.
        """
        try:
            length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            length = -1
        self.close_connection = True
        if length > 0:
            self._drain_request_body(length)
        self.send_error(status, message)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        """Parse the request body, or answer the client and return ``None``."""
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= self._MCP_MAX_BODY:
            # Drain (bounded) the rejected body and close the connection:
            # answering while the request body is still in flight leaves
            # unread bytes on the socket, and on Windows the abort that
            # follows can reach the client before the 413 response does
            # (WinError 10053 in urllib).  Closing makes the close explicit
            # instead of relying on the OS teardown.
            self.close_connection = True
            self._drain_request_body(length)
            self.send_error(413, "Body too large")
            return None
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json({"ok": False, "error": f"bad request body: {exc}"})
            return None
        return payload

    def do_POST(self) -> None:
        try:
            self._do_post()
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _do_post(self) -> None:
        path = urlparse(self.path).path
        if path in self._CHAT_POST_PATHS:
            self._chat_post(path)
            return
        if path in self._STEERING_POST_PATHS:
            self._steering_post(path)
            return
        if path not in self._MCP_POST_PATHS:
            self.send_error(404, "Not found")
            return
        if not self._post_guard_ok("MCP"):
            return
        payload = self._read_json_body()
        if payload is None:
            return
        name = str(payload.get("name", ""))
        try:
            if path == "/api/mcp/connect":
                result = self._mcp().connect(name)
                self._send_json({"ok": True, "status": result})
            elif path == "/api/mcp/disconnect":
                self._mcp().disconnect(name)
                self._send_json({"ok": True})
            else:
                text = self._mcp().call_tool(
                    str(payload.get("server", "")),
                    str(payload.get("tool", "")),
                    payload.get("arguments") or {},
                )
                self._send_json({"ok": True, "result": text})
        except Exception as exc:  # surface manager/protocol errors to the UI
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @staticmethod
    def _mcp() -> Any:
        # Late import: keeps monitoring free of any hard dependency on the
        # mcp package when only metrics are served.
        from agent_core.mcp.manager import get_manager

        return get_manager()

    def _mcp_state(self) -> Dict[str, Any]:
        mgr = self._mcp()
        state = {
            "servers": mgr.status(),
            "llm_catalog": mgr.llm_catalog(),
        }
        return state

    def _mcp_tools(self, params: Dict[str, List[str]]) -> Dict[str, Any]:
        names = params.get("server", [])
        if not names:
            return {"error": "missing ?server="}
        try:
            return {"server": names[0], "tools": self._mcp().tools(names[0])}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _send_mcp_page(self) -> None:
        """Serve static/mcp.html verbatim."""
        page_path = os.path.join(self._base_dir, "static", "mcp.html")
        if not os.path.isfile(page_path):
            self.send_error(404, "mcp.html not found")
            return
        with open(page_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _send_sse_stream(
        self, service: Any, message: str, reasoning_effort: Any
    ) -> None:
        """Stream one turn as Server-Sent Events.

        The response is EOF-delimited: this is an HTTP/1.0 handler and no
        ``Content-Length`` can be known up front, so the END OF THE BODY is the
        connection close.  ``Connection: close`` is therefore not a nicety —
        announcing ``keep-alive`` here left the socket open after ``event:
        done``, and the page reads the stream with ``while (true) { await
        reader.read() }``, which only exits on ``done === true``.  The reader
        blocked forever AFTER the answer frame had already arrived, so the turn
        never committed and the page looked frozen with the answer missing:
        reported as "the page was not updated, and the last answer is missing".
        ``send_header`` sets ``close_connection`` for us.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event in service.stream(message, reasoning_effort=reasoning_effort):
                self.wfile.write(event.encode("utf-8"))
                self.wfile.flush()
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _send_chat_page(self) -> None:
        """Serve static/chat.html verbatim (alternate chat surface).

        ``no-store`` is deliberate: without a cache header a browser may keep
        rendering an OLD copy of this page, so a fixed page still looked broken
        after a hard refresh (reported as "Ctrl-F5 shows the shortcuts dialog
        and the raw script under Send").  The page is one small local file, so
        re-fetching it per load costs nothing and guarantees the code the user
        runs is the code on disk.
        """
        page_path = os.path.join(self._base_dir, "static", "chat.html")
        if not os.path.isfile(page_path):
            self.send_error(404, "chat.html not found")
            return
        with open(page_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    # -- Alternate chat endpoints ------------------------------------------
    #
    # Same CSRF/Host guard and body cap as MCP.  The wired service runs the
    # REPL's own turn pipeline (see chat_api.AgentTurnRunner), so these
    # endpoints can execute tools exactly as a terminal turn can — which is
    # why the loopback-only bind and the POST guard above are mandatory.

    def _chat_service(self) -> Optional[Any]:
        # Read through the instance so a SUBCLASS may declare its own wiring.
        # ``configure()`` still assigns on ``DashboardAPIHandler`` itself, and
        # that class attribute stays visible here — but a test (or a metrics-only
        # handler subclass) that sets ``Handler._chat = None`` must actually win
        # over a service a previous configure() left on the base class.
        return self._chat

    def _chat_history(self) -> Dict[str, Any]:
        service = self._chat_service()
        if service is None:
            return {"error": "chat not configured", "messages": [], "model": "unloaded"}
        # Resolve the agent on a page load so the badge can show the real model
        # instead of "unloaded"/"unknown" before the first message is sent.
        # This is the one place a badge read is allowed to boot the backend.
        model = service.model_name
        resolver = getattr(service, "_resolve_agent", None)
        if callable(resolver):
            try:
                agent = resolver()
                name = getattr(agent, "model_name", None)
                if name:
                    model = str(name)
            except Exception:
                pass
        return {
            "messages": service.history(),
            "model": model,
        }

    def _chat_commands(self) -> Dict[str, Any]:
        """The REPL's slash-command catalog for the chat page (read-only GET)."""
        service = self._chat_service()
        if service is None:
            return {"commands": [], "error": "chat not configured"}
        try:
            commands = service.commands()
        except Exception as exc:  # never 500 a read-only listing
            return {"commands": [], "error": f"{type(exc).__name__}: {exc}"}
        return {"commands": commands, "count": len(commands)}

    def _chat_models(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """The model catalogue for the page's picker (read-only GET).

        ``?fresh=1`` bypasses the short cache: the page asks for a fresh read
        when the user reopens the picker, because a model may have just been
        loaded or unloaded in the provider.
        """
        service = self._chat_service()
        if service is None:
            return {"groups": [], "count": 0, "error": "chat not configured"}
        raw_fresh = str((params or {}).get("fresh", [""])[0]).strip()
        fresh = raw_fresh in ("1", "true", "yes")
        try:
            return service.models(fresh=fresh)
        except Exception as exc:  # never 500 a read-only listing
            return {
                "groups": [],
                "count": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _chat_post(self, path: str) -> None:
        if not self._post_guard_ok("chat"):
            return
        payload = self._read_json_body()
        if payload is None:
            return
        service = self._chat_service()
        if service is None:
            # Metrics-only dashboard (no chat wired): say so instead of 500.
            self._send_json(
                {"ok": False, "error": "chat not configured on this dashboard"}
            )
            return
        if path == "/api/chat/reset":
            service.reset()
            self._send_json({"ok": True})
            return
        if path == "/api/chat/models/select":
            # The picker's action.  Listed in _CHAT_POST_PATHS but dispatched
            # HERE: without this branch the request fell through to send(""),
            # so a pick answered "message is required" and select_model was
            # never called - "nothing happens" from the page.
            model = str(payload.get("model") or payload.get("value") or "").strip()
            provider = payload.get("provider")
            provider = str(provider).strip() if provider else None
            if not model:
                self._send_json({"ok": False, "error": "a model name is required"})
                return
            try:
                self._send_json(service.select_model(model, provider))
            except Exception as exc:  # never 500 a user action
                self._send_json(
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                )
            return
        if path == "/api/chat/stream":
            self._send_sse_stream(
                service,
                str(payload.get("message", "")),
                payload.get("reasoning_effort"),
            )
            return
        # send() serialises the turn internally and never raises.
        self._send_json(
            service.send(
                str(payload.get("message", "")),
                reasoning_effort=payload.get("reasoning_effort"),
            )
        )

    def _send_autonomous_page(self) -> None:
        """Serve static/autonomous.html verbatim (real-time autonomous view)."""
        page_path = os.path.join(self._base_dir, "static", "autonomous.html")
        if not os.path.isfile(page_path):
            self.send_error(404, "autonomous.html not found")
            return
        with open(page_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    #: A run-status heartbeat older than this (seconds) means the process is
    #: assumed dead even if it left ``running=true`` (e.g. it was killed).
    _AUTONOMOUS_STALE_SECONDS = 180

    def _steering_post(self, path: str) -> None:
        """Enqueue mid-run steering text for the live agent's running turn.

        This is the INPUT half of steering: the tool loop drains the queue at
        safe checkpoints, so text posted here reaches the model before its next
        decision.  A POST writes NOTHING except the in-memory queue - it runs
        no tool and starts no turn (that is /api/chat/send), which keeps this
        endpoint safe to call while a run is in flight.

        Guarded like every other POST: loopback Origin/Host only, bounded body.
        """
        if not self._post_guard_ok("steering"):
            return
        payload = self._read_json_body()
        if payload is None:
            return
        text = str(payload.get("text", ""))
        service = self._chat_service()
        if service is None:
            # Metrics-only dashboard (no chat wired): say so instead of 500.
            self._send_json({
                "ok": False,
                "error": "chat not configured on this dashboard",
            })
            return
        agent = None
        resolver = getattr(service, "_resolve_agent", None)
        if callable(resolver):
            try:
                agent = resolver()
            except Exception:  # a dead backend must not 500 the caller
                agent = None
        queue = getattr(agent, "steering_queue", None) if agent else None
        if not callable(queue):
            # No live agent to steer: a metrics-only dashboard (no chat), a
            # service that cannot resolve an agent, or an agent-like object
            # without the accessor.  Name both causes so the caller is never
            # told "run Agent1" when the real problem is the wiring.
            self._send_json({
                "ok": False,
                "error": "no live agent session - steering needs a running "
                         "Agent1 (chat not configured on this dashboard?)",
            })
            return
        inbox = queue()
        if inbox is None:  # pragma: no cover - fail-open in steering_queue
            self._send_json({"ok": False, "error": "steering unavailable"})
            return
        accepted = inbox.push(text)
        self._send_json({
            "ok": accepted,
            "pending": inbox.pending(),
            "dropped": inbox.dropped_count,
            "reason": ("" if accepted else
                       "empty text, or the steering queue is full"),
        })

    def _steering_state(self, params: Dict[str, list]) -> Dict[str, Any]:
        """Report (and optionally drain) the live agent's steering inbox.

        Read-only GET on purpose: pushing a steering message is done through
        the chat surface, not this endpoint, so a page poll cannot inject text.
        ``?drain=1`` empties the queue and returns the messages - for a
        dashboard that wants to show what the running turn received.
        """
        agent = None
        service = self._chat_service()
        resolver = getattr(service, "_resolve_agent", None)
        if callable(resolver):
            try:
                agent = resolver()
            except Exception:  # a dead backend must not 500 a poll
                agent = None
        # The PUBLIC accessor (a method), not the private attribute: AgentCore
        # creates the inbox lazily on first use, so reading _steering_queue
        # would report "empty" for an agent that has never steered. Resolved
        # exactly as the POST half does.
        queue = getattr(agent, "steering_queue", None) if agent else None
        inbox = queue() if callable(queue) else None
        if inbox is None:
            return {"pending": 0, "messages": [], "dropped": 0}
        drain = (params.get("drain") or [""])[0].lower() in ("1", "true", "yes")
        messages = inbox.drain() if drain else []
        return {
            "pending": inbox.pending(),
            "messages": messages,
            "dropped": inbox.dropped_count,
        }

    def _autonomous_status(self) -> Dict[str, Any]:
        """Assemble the live autonomous-run state for the dashboard.

        Merges the per-phase beacon (run_status.json), the latest finished
        iteration summary (summary.json), the cross-iteration history
        (run_history.jsonl) and the most recent commits, plus a derived
        ``running`` flag so the UI can show a live/idle indicator.  ``history``
        is delivered newest-first (by timestamp, iteration as tiebreaker) so the
        dashboard table shows the latest iteration at the top.
        """
        from harnessfix.progress import read_history, read_progress

        status = read_progress()
        # Derive liveness: explicit running flag AND a recent heartbeat.
        now = time.time()
        ts = status.get("ts")
        stale = (
            not isinstance(ts, (int, float))
            or (now - float(ts)) > self._AUTONOMOUS_STALE_SECONDS
        )
        running = bool(status.get("running")) and not stale
        if "running" in status:
            status = dict(status)
            status["running"] = running

        # Latest summary.json (written at end of each iteration).
        summary: Dict[str, Any] = {}
        summary_path = os.path.join(
            self._base_dir, "reports", "harnessfix", "summary.json"
        )
        if os.path.isfile(summary_path):
            try:
                summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                summary = {}

        history = read_history(limit=50)
        # The dashboard table reads the most recent iteration first, so deliver
        # history newest-first (records are appended chronologically; sort by
        # timestamp with iteration as a stable tiebreaker).
        history = sorted(
            history,
            key=lambda r: (r.get("timestamp") or 0, r.get("iteration") or 0),
            reverse=True,
        )

        # Recent commits touching the autonomous run (most recent first).
        recent_commits: list[str] = []
        try:
            out = subprocess.run(
                ["git", "log", "-5", "--oneline"],
                cwd=self._base_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=5,
            )
            if out.returncode == 0:
                recent_commits = [ln for ln in out.stdout.splitlines() if ln.strip()]
                seams.seam_ok("git-log")
        except Exception as exc:
            # A missing/failing git binary degrades the panel to no commits, so
            # the request still succeeds — but silently returning [] makes an
            # unreachable repo indistinguishable from "no commits", which is
            # the ambiguity the metrics fix in harnessfix.scoring removed.
            seams.warn_once(
                logger, "git-log", "git log unavailable for recent commits", exc
            )
            recent_commits = []

        # Wiki knowledge state (WikiSkill layer 2). Fail-open: absent/corrupt
        # wiki yields an empty dict so the dashboard degrades gracefully.
        wiki_stats: Dict[str, Any] = {}
        try:
            from harnessfix.wiki import wiki_stats as _wiki_stats

            wiki_path = os.path.join(self._base_dir, "reports", "wiki", "wiki.jsonl")
            if not os.path.isfile(wiki_path):
                # Fall back to the repo-root wiki (module-level default).
                wiki_path = None
            wiki_stats = _wiki_stats(path=Path(wiki_path) if wiki_path else None) or {}
            seams.seam_ok("wiki")
        except Exception as exc:
            # "wiki is empty" and "the wiki seam is broken" both produced {},
            # so a broken import or a corrupt line looked like a fresh install.
            seams.warn_once(logger, "wiki", "wiki stats unavailable", exc)
            wiki_stats = {}

        return {
            "status": status,
            "summary": summary,
            "history": history,
            "recent_commits": recent_commits,
            "wiki": wiki_stats,
            "server_time": now,
        }

    def _drain_request_body(self, length: int) -> None:
        """Read and discard up to ``_MCP_MAX_BODY`` bytes of request body.

        Used on the 413 path: leaving the rejected body in the socket buffer
        makes the connection's teardown an abort on Windows, which can reach
        the client before the response does.  The drain is bounded so a
        hostile Content-Length cannot make us read unbounded data.
        """
        remaining = min(max(length, 0), self._MCP_MAX_BODY)
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 8192))
            if not chunk:
                break
            remaining -= len(chunk)

    def _send_json(self, data: Dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-response (browser tab closed, timeout,
            # or the polling loop aborted the request).  Nothing to send back;
            # swallowing here keeps the server thread alive instead of logging
            # a spurious exception for every such client.
            pass

    def _send_static(self, path: str) -> None:
        """Serve files from the repository static/ directory."""
        rel = path.lstrip("/")
        if ".." in rel:
            self.send_error(403, "Forbidden")
            return
        full = os.path.join(self._base_dir, rel)
        if not os.path.isfile(full):
            self.send_error(404, "Not found")
            return
        with open(full, "rb") as f:
            body = f.read()
        ctype = self._content_type(full)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        # HTML pages get the same no-store treatment as /chat: this route is a
        # SECOND way to reach the very same file (``/static/chat.html``), and
        # without a cache header a browser could keep rendering the old copy
        # after an edit - the reported "Ctrl-F5 still shows the shortcuts
        # dialog and the raw script under Send".  Assets keep default caching.
        if ctype.startswith("text/html"):
            self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _send_html_page(self) -> None:
        """Assemble partials into the TTTHEME dashboard page and serve it."""
        index_path = os.path.join(self._base_dir, "static", "index.html")
        if not os.path.isfile(index_path):
            self.send_error(404, "index.html not found")
            return
        with open(index_path, "r", encoding="utf-8") as f:
            page = f.read()
        partials = {
            "@@HEAD@@": self._read_partial("_head.html"),
            "@@SIDEBAR@@": self._read_partial("_sidebar.html"),
            "@@HEADER@@": self._read_partial("_header.html"),
            "@@FOOTER@@": self._read_partial("_footer.html"),
        }
        for marker, content in partials.items():
            page = page.replace(marker, content)
        body = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    @staticmethod
    def _read_partial(name: str) -> str:
        base = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        path = os.path.join(base, "partials", name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except OSError:
            return ""

    @staticmethod
    def _content_type(path: str) -> str:
        mapping = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".woff": "font/woff",
            ".woff2": "font/woff2",
            ".ttf": "font/ttf",
            ".eot": "application/vnd.ms-fontobject",
        }
        ext = os.path.splitext(path)[1].lower()
        return mapping.get(ext, "application/octet-stream")

    def _maybe_refresh(self) -> None:
        """Run the optional refresh hook before serving an API request."""
        # Read via the CLASS: a plain-function class attribute accessed through
        # the instance would bind as a method (descriptor protocol) and then be
        # called with a stray ``self`` — silently breaking the hook.
        fn = type(self)._refresh
        if fn is None or self._collector is None:
            return
        try:
            fn(self._collector)
            seams.seam_ok("refresh")
        except Exception as exc:
            # This is the most consequential of the swallowed seams in this
            # handler: the hook is what pulls cross-process events into the
            # collector, so a broken hook means every metric panel silently
            # serves STALE data with nothing anywhere saying so. Warn instead
            # of ``pass`` (once per distinct failure — this runs per request).
            seams.warn_once(
                logger,
                "refresh",
                "metrics refresh hook failed; panels may be stale",
                exc,
            )

    def _snapshot(self) -> Dict[str, Any]:
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        snapshot = dict(self._collector.snapshot())
        typed_snapshot: Dict[str, Any] = snapshot
        typed_snapshot["status"] = "ok"
        return typed_snapshot

    def _tokens(self) -> Dict[str, Any]:
        """Token efficiency: live collector metrics + read-only ledger history.

        Counters/histograms come from the shared MetricsCollector (fed by
        ``record_plan_token_metrics`` at plan finish, mirrored across
        processes via the event file).  The per-plan history is read from the
        ``executions.jsonl`` ledger lines written by ``write_plan_evaluation``
        - strictly read-only: this endpoint never writes any file and touches
        no Kanban surface.
        """
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        snapshot = self._collector.snapshot()
        counters = self._extract_metrics(snapshot, "counters")
        gauges = self._extract_metrics(snapshot, "gauges")

        def _summary(name: str) -> Dict[str, float]:
            return self._collector.histogram_summary(name)

        plans_finished = counters.get("plans.finished.count", 0.0)
        tokens_total = counters.get("tokens.plan.total", 0.0)
        response: Dict[str, Any] = {
            "plans_finished": plans_finished,
            "tokens_total": tokens_total,
            # Mean tokens per finished plan (facts only; 0 plans -> None).
            "tokens_per_plan": (
                tokens_total / plans_finished if plans_finished else None
            ),
            "last_tokens": gauges.get("last.tokens.plan.total"),
            "last_score": gauges.get("last.plans.efficiency.score"),
            "total_summary": _summary("tokens.plan.total"),
            "per_task_summary": _summary("tokens.plan.per_task"),
            # Per-component distributions (prompt / completion) recorded by
            # record_token_histograms; summaries of empty histograms are
            # count=0, so the panel shows nothing until facts exist.
            "prompt_summary": _summary("tokens.run.prompt"),
            "completion_summary": _summary("tokens.run.completion"),
            "score_summary": _summary("plans.efficiency.score"),
            "history": self._token_history(limit=20),
        }
        return response

    #: Ledger note format written by harnessfix.plan_eval.write_plan_evaluation.
    _TOKEN_NOTE_RE = None  # compiled lazily below

    @classmethod
    def _token_note_re(cls):
        if cls._TOKEN_NOTE_RE is None:
            import re as _re

            cls._TOKEN_NOTE_RE = _re.compile(
                r"plan (?P<plan_id>.*?): score=(?P<score>[\d.]+) "
                r"tasks=(?P<completed>\S+)/(?P<planned>\S+) "
                r"tokens=(?P<tokens>\d+|None)"
            )
        return cls._TOKEN_NOTE_RE

    def _token_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Newest ``limit`` plan evaluations from the execution ledger.

        Parses the note of every ``plan_evaluation`` line in
        ``reports/history/executions.jsonl`` (the artifact Phase 1/2 write).
        Read-only; any unreadable/corrupt source degrades to an empty list.
        """
        import json as _json
        import os as _os

        ledger = _os.path.join(
            self._base_dir, "reports", "history", "executions.jsonl"
        )
        records: List[Dict[str, Any]] = []
        try:
            with open(ledger, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
        except OSError:
            return records
        rx = self._token_note_re()
        for raw in reversed(lines):
            try:
                line = _json.loads(raw)
            except Exception:
                continue
            if not isinstance(line, dict) or line.get("command") != "plan_evaluation":
                continue
            m = rx.search(str(line.get("note", "")))
            if not m:
                continue

            def _num(text: str):
                return None if text == "None" else int(text)

            records.append(
                {
                    "ts": line.get("ts"),
                    "plan_id": m.group("plan_id"),
                    "outcome": line.get("outcome"),
                    "score": float(m.group("score")),
                    "tasks_completed": _num(m.group("completed")),
                    "tasks_planned": _num(m.group("planned")),
                    "tokens": _num(m.group("tokens")),
                }
            )
            if len(records) >= limit:
                break
        return records

    def _prompt_cache(self) -> Dict[str, Any]:
        """Prompt/template-cache hit-miss stats (overall + per command)."""
        try:
            from agent_core.llm.prompt_cache import get_prompt_cache_stats

            data = get_prompt_cache_stats()
            if not isinstance(data, dict):
                data = {}
            data.setdefault("overall", {})
            data.setdefault("by_command", {})
            return data
        except Exception as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "overall": {},
                "by_command": {},
            }

    def _extract_metrics(self, snapshot: Dict[str, Any], key: str) -> Dict[str, float]:
        raw = snapshot.get(key, {})
        result: Dict[str, float] = {}
        if isinstance(raw, dict):
            for name, value in raw.items():
                if isinstance(value, (int, float)):
                    result[name] = float(value)
        return result

    def _counters(self) -> Dict[str, Any]:
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        counters = self._extract_metrics(self._collector.snapshot(), "counters")
        response: Dict[str, Any] = {"counters": counters}
        return response

    def _gauges(self) -> Dict[str, Any]:
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        gauges = self._extract_metrics(self._collector.snapshot(), "gauges")
        response: Dict[str, Any] = {"gauges": gauges}
        return response

    def _histogram(self, params: Dict[str, List[str]]) -> Dict[str, Any]:
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        names = params.get("name", [])
        metric_name = names[0] if names else ""
        summary = dict(self._collector.histogram_summary(metric_name))
        response: Dict[str, Any] = {
            "histogram": summary,
            "metric_name": metric_name,
            #: Raw sample lists per metric (most recent last) so the UI can
            #: bin them into a distribution chart. Copies, safe to serialize.
            "samples": self._collector.all_histogram_samples(),
        }
        return response

    def _serialize_rule(self, rule: AlertRule) -> Dict[str, Any]:
        response: Dict[str, Any] = {
            "name": rule.name,
            "metric_name": rule.metric_name,
            "threshold": rule.threshold,
            "comparison_operator": rule.comparison_operator,
            "severity": rule.severity,
            "cooldown_seconds": rule.cooldown_seconds,
        }
        return response

    def _serialize_event(self, event: AlertEvent) -> Dict[str, Any]:
        response: Dict[str, Any] = {
            "rule_name": event.rule_name,
            "triggered_at": event.triggered_at,
            "current_value": event.current_value,
            "threshold": event.threshold,
            "severity": event.severity,
            "message": event.message,
        }
        return response

    def _alerts(self) -> Dict[str, Any]:
        rules = [self._serialize_rule(r) for r in self._alert_rules]
        if self._evaluate_alerts is None:
            return {"error": "alert evaluator unavailable", "rules": rules}
        events = list(self._evaluate_alerts(list(self._alert_rules)))
        response: Dict[str, Any] = {
            "alerts": [self._serialize_event(e) for e in events],
            "count": len(events),
            "rules": rules,
        }
        return response

    def _log(self) -> Dict[str, Any]:
        if self._collector is None:
            return {"error": "metrics collector unavailable"}
        metrics = self._collector.get_metrics()
        records = [
            {
                "timestamp": m.timestamp,
                "name": m.name,
                "type": m.metric_type.value,
                "value": m.value,
            }
            for m in metrics[-100:]
        ]
        records.reverse()
        return {"records": records}


class DashboardAPIServer:
    """Serves the monitoring dashboard API over HTTP."""

    def __init__(self, collector: MetricsCollector, port: int = 8080) -> None:
        self._collector: MetricsCollector = collector
        self._port: int = port
        self._server: Optional[ThreadingHTTPServer] = None
        #: Instance-level pre-request hook; used when ``start()``/``run()`` are
        #: called without an explicit ``refresh=`` argument.
        self._refresh: Optional[Callable[[MetricsCollector], None]] = None

    def set_refresh(
        self, refresh: Optional[Callable[[MetricsCollector], None]]
    ) -> None:
        """Register a pre-request hook (e.g. a shared metrics-file tailer)."""
        self._refresh = refresh

    def get_refresh(self) -> Optional[Callable[[MetricsCollector], None]]:
        """Return the registered pre-request hook (if any)."""
        return self._refresh

    def configure(
        self,
        alert_rules: List[AlertRule],
        evaluate_alerts: Optional[Callable[[List[AlertRule]], List[AlertEvent]]] = None,
        refresh: Optional[Callable[[MetricsCollector], None]] = None,
        chat: Optional[Any] = None,
    ) -> None:
        DashboardAPIHandler._collector = self._collector
        DashboardAPIHandler._alert_rules = list(alert_rules)
        DashboardAPIHandler._evaluate_alerts = evaluate_alerts
        DashboardAPIHandler._refresh = refresh if refresh is not None else self._refresh
        # ``chat=None`` keeps a previously wired service (an explicit disconnect
        # is not a use case) but leaves a metrics-only dashboard with 503s.
        if chat is not None:
            DashboardAPIHandler._chat = chat

    def set_chat(self, chat: Optional[Any]) -> None:
        """Wire (or clear) the alternate-chat service."""
        DashboardAPIHandler._chat = chat

    def start(
        self,
        alert_rules: Optional[List[AlertRule]] = None,
        evaluate_alerts: Optional[Callable[[List[AlertRule]], List[AlertEvent]]] = None,
        refresh: Optional[Callable[[MetricsCollector], None]] = None,
        chat: Optional[Any] = None,
    ) -> ThreadingHTTPServer:
        if refresh is not None:
            self.set_refresh(refresh)
        self.configure(alert_rules or [], evaluate_alerts, self._refresh, chat)
        server = _quiet_server_class(ThreadingHTTPServer)(
            ("localhost", self._port), DashboardAPIHandler
        )
        self._server = server
        return server

    def run(
        self,
        alert_rules: Optional[List[AlertRule]] = None,
        evaluate_alerts: Optional[Callable[[List[AlertRule]], List[AlertEvent]]] = None,
        refresh: Optional[Callable[[MetricsCollector], None]] = None,
        chat: Optional[Any] = None,
    ) -> None:
        server = self.start(alert_rules or [], evaluate_alerts, refresh, chat)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Silenced exception in dashboard_api.py:291")
        finally:
            self.stop(server)

    def stop(self, server: ThreadingHTTPServer) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


__all__: List[str] = ["DashboardAPIHandler", "DashboardAPIServer"]
