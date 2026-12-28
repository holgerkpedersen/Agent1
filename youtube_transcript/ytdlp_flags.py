"""yt-dlp network flags shared by the caption and audio downloads.

YouTube answers an unprotected yt-dlp request in two unhelpful ways, and each
one needs its own flag:

``--js-runtimes node --remote-components ejs:github``
    The player response is protected by a JavaScript challenge.  Without a JS
    runtime yt-dlp cannot solve it and the download dies with ``HTTP Error
    403: Forbidden``.
``--impersonate chrome``
    Makes the request carry a real browser TLS fingerprint, which is what
    keeps YouTube from throttling the machine with ``HTTP Error 429: Too Many
    Requests``.

Impersonation is conditional.  It needs the ``curl_cffi`` package, and when
that package is absent yt-dlp prints "The extractor specified to use
impersonation for this download, but no impersonate target is available" and
fails if ``--impersonate`` was requested explicitly.  :func:`network_flags`
therefore adds the flag only when the dependency can be found, so the same
call site works on a machine with curl_cffi and on one without it.
"""

from __future__ import annotations

import importlib.util

#: Runtime that solves YouTube's JS challenge, and the source of the EJS
#: solver when no local copy is bundled.
JS_RUNTIME_FLAGS = ("--js-runtimes", "node", "--remote-components", "ejs:github")

#: Browser profile to imitate.  yt-dlp accepts a bare client name and resolves
#: it to the newest target the installed curl_cffi supports.
IMPERSONATE_TARGET = "chrome"

#: Seconds to wait between attempts after a YouTube 429.  Three waits, four
#: attempts.  Deliberately short: a command that hangs for minutes is worse
#: than one that reports the limit and lets the caller retry later.
BACKOFF_SECONDS = (2.0, 5.0, 12.0)


def is_rate_limit(detail: str) -> bool:
    """True when yt-dlp output reports a YouTube rate limit (HTTP 429)."""
    return "429" in detail or "too many requests" in detail.lower()


def impersonate_target() -> str | None:
    """Return the impersonation target, or ``None`` when it cannot work.

    ``curl_cffi`` is the dependency yt-dlp uses for TLS impersonation.  The
    lookup is a ``find_spec`` probe, so the package is never imported here.
    """
    try:
        found = importlib.util.find_spec("curl_cffi")
    except (ImportError, ValueError):  # pragma: no cover - broken interpreter
        return None
    return IMPERSONATE_TARGET if found is not None else None


def network_flags() -> list[str]:
    """Return the yt-dlp flags every YouTube request needs."""
    flags = list(JS_RUNTIME_FLAGS)
    target = impersonate_target()
    if target:
        flags += ["--impersonate", target]
    return flags


__all__ = [
    "BACKOFF_SECONDS",
    "IMPERSONATE_TARGET",
    "JS_RUNTIME_FLAGS",
    "impersonate_target",
    "is_rate_limit",
    "network_flags",
]
