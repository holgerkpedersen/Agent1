"""Google OAuth2 authentication with a local token cache.

One-time login: the user opens the browser, authorizes with their Google
account, and the tool caches the access/refresh tokens in a file outside the
repo (``~/.youtube_transcript/google_token.json``). Every later run reuses the
cached refresh token silently — no re-login.

The OAuth client ID/secret come from the environment
(``GOOGLE_OAUTH_CLIENT_ID`` / ``GOOGLE_OAUTH_CLIENT_SECRET``) or from
``~/.youtube_transcript/config.json`` (``{"client_id": ..., "client_secret": ...}``).
"""

from __future__ import annotations

import http.server
import json
import secrets
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import requests

AUTH_URL = "https://accounts.google.com/o/oauth2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"
DEFAULT_TOKEN_PATH = Path.home() / ".youtube_transcript" / "google_token.json"
DEFAULT_CONFIG_PATH = Path.home() / ".youtube_transcript" / "config.json"


class GoogleAuthError(RuntimeError):
    """Raised when Google authentication cannot be completed."""


class GoogleAuth:
    def __init__(
        self,
        client_id: str | None,
        client_secret: str | None,
        *,
        token_path: Path | str | None = None,
        timeout: int = 30,
    ) -> None:
        if not client_id or not client_secret:
            raise GoogleAuthError(
                "Missing Google OAuth client credentials. Set "
                "GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET, or create "
                '~/.youtube_transcript/config.json with {"client_id": ..., '
                '"client_secret": ...}. See docs/youtube_transcript.md for how to '
                "create an OAuth client."
            )
        self.client_id = client_id
        self.client_secret = client_secret
        self.token_path = (
            Path(token_path) if token_path is not None else DEFAULT_TOKEN_PATH
        )
        self.timeout = timeout

    # -- token cache ------------------------------------------------------

    def _load_cached(self) -> dict | None:
        try:
            with self.token_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and data.get("access_token"):
                return data
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def _save_cached(self, token: dict) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        with self.token_path.open("w", encoding="utf-8") as fh:
            json.dump(token, fh, indent=2)

    # -- public API --------------------------------------------------------

    def get_access_token(self) -> str:
        """Return a valid access token, refreshing or logging in as needed."""
        cached = self._load_cached()
        if cached:
            expires_at = cached.get("expires_at", 0)
            if expires_at > time.time() + 60:
                return cached["access_token"]
            refresh_token = cached.get("refresh_token")
            if refresh_token:
                return self._refresh(refresh_token)
        return self._interactive_flow()

    # -- internals ---------------------------------------------------------

    def _refresh(self, refresh_token: str) -> str:
        try:
            resp = requests.post(
                TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise GoogleAuthError(f"Token refresh failed: {exc}") from exc

        access_token = data.get("access_token")
        if not access_token:
            raise GoogleAuthError("Token refresh returned no access_token")
        expires_in = int(data.get("expires_in", 3600))
        refresh = data.get("refresh_token") or refresh_token
        self._save_cached(
            {
                "access_token": access_token,
                "refresh_token": refresh,
                "expires_at": time.time() + expires_in,
                "scope": data.get("scope", SCOPE),
            }
        )
        return access_token

    def _interactive_flow(self) -> str:
        port = _pick_free_port()
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        state = secrets.token_urlsafe(16)
        params = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
        auth_url = f"{AUTH_URL}?{urllib.parse.urlencode(params)}"

        code = self._run_local_server(port, state)
        webbrowser.open(auth_url)
        if code is None:
            raise GoogleAuthError(
                "Google authorization did not complete (no callback received). "
                "Re-run the command and authorize in the browser."
            )

        try:
            resp = requests.post(
                TOKEN_URL,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": redirect_uri,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise GoogleAuthError(f"Authorization code exchange failed: {exc}") from exc

        access_token = data.get("access_token")
        if not access_token:
            raise GoogleAuthError("Google returned no access_token")
        expires_in = int(data.get("expires_in", 3600))
        refresh = data.get("refresh_token")
        if not refresh:
            raise GoogleAuthError(
                "Google did not return a refresh_token. Re-run with prompt=consent "
                "and revoke prior access in the Google account settings if needed."
            )
        self._save_cached(
            {
                "access_token": access_token,
                "refresh_token": refresh,
                "expires_at": time.time() + expires_in,
                "scope": data.get("scope", SCOPE),
            }
        )
        return access_token

    def _run_local_server(self, port: int, expected_state: str) -> str | None:
        holder: dict[str, str | None] = {"code": None}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (stdlib naming)
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                if params.get("state", [None])[0] != expected_state:
                    self.send_error(400, "State mismatch")
                    return
                code = params.get("code", [None])[0]
                if not code:
                    self.send_error(400, "No code in callback")
                    return
                holder["code"] = code
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<html><body>Authorization complete. "
                    b"You can close this tab.</body></html>"
                )

            def log_message(self, *_args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        # Wait for the callback; the user must authorize in the browser.
        for _ in range(300):  # ~5 minutes
            if holder["code"]:
                break
            time.sleep(0.1)
        server.shutdown()
        server.server_close()
        return holder["code"]


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def load_credentials(
    config_path: Path | str | None = None,
) -> tuple[str | None, str | None]:
    """Load OAuth client ID/secret from env vars or a config file."""
    import os

    client_id = os.environ.get("GOOGLE_OAUTH_CLIENT_ID")
    client_secret = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET")
    if client_id and client_secret:
        return client_id, client_secret

    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None, None
    return data.get("client_id"), data.get("client_secret")
