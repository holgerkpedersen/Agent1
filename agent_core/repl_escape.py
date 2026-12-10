"""Escape-to-stop for the interactive REPL chat loop.

The dashboard page (``static/chat.html``) already treats a bare ``Escape``
press as "I am done waiting for this answer" — nothing is open, a turn is
running, so it aborts that turn.  The REPL had no equivalent: while a turn is
running it sits inside ``await agent.chat_nlp(...)`` and the terminal is held
by the model call, so the only way out was Ctrl+C (which kills the turn AND,
on Windows, can take the whole interactive loop with it).

This module gives the REPL the page's semantics: a turn runs as a task while a
cheap poller watches the keyboard; a bare ``Escape`` stops the running turn,
leaves the session alive, and returns the user to the prompt.  Ctrl+C keeps
its old behaviour (handled by the caller).

Platform notes
--------------
* Windows: ``msvcrt.kbhit``/``getwch`` peek without blocking.  Keys that are
  NOT Escape are pushed straight back into the console input buffer with
  ``msvcrt.ungetch``, so type-ahead is never swallowed.
* POSIX: ``select`` on stdin; a lone ``\\x1b`` is an Escape, while an escape
  *sequence* (arrow keys and friends) arrives with following bytes and is
  buffered for the next prompt instead of stopping the turn.

Both paths are injectable, so the tests drive them without a real console.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any, Awaitable, Callable, Optional, Protocol

from agent_core.colors import gray, yellow

#: How often the keyboard is polled while a turn runs.  Small enough that
#: Escape feels immediate, large enough to stay free on the event loop.
POLL_INTERVAL_SEC = 0.02

#: POSIX only: how long to wait for further bytes before calling a lone ESC
#: a real Escape press rather than the start of an arrow-key sequence.
_SEQUENCE_GRACE_SEC = 0.05

ESCAPE_STOP_MESSAGE = (
    "  Stopped by user (Escape) — the current turn was aborted, "
    "the session is still live."
)


class KeySource(Protocol):
    """A keyboard peek/poll source (one implementation per platform)."""

    def available(self) -> bool:
        """True when a real terminal is attached and polling is meaningful."""

    def read(self) -> Optional[str]:
        """Return ``"escape"`` for a bare Escape press, else ``None``."""

    def take_typed_ahead(self) -> str:
        """Text that was buffered instead of being stopped on (may be "")."""


class _NullKeys:
    """Fallback when stdin is not a terminal: nothing is ever an Escape."""

    def available(self) -> bool:
        return False

    def read(self) -> Optional[str]:
        return None

    def take_typed_ahead(self) -> str:
        return ""


class WindowsKeys:
    """Escape detection on Windows through ``msvcrt`` (non-blocking peek).

    ``module`` is injectable so tests can supply a stub without a console.
    """

    def __init__(self, module: Any = None, stream: Any = None) -> None:
        if module is None:
            import msvcrt as module  # noqa: PLC0415 - platform-only import
        self._msvcrt = module
        self._stream = stream if stream is not None else sys.stdin
        self._typed_ahead = ""

    def available(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.isatty())
        except Exception:
            return False

    def read(self) -> Optional[str]:
        try:
            if not self._msvcrt.kbhit():
                return None
            key = self._msvcrt.getwch()
        except Exception:  # console gone away mid-turn: stop watching
            return None
        if key == "\x1b":
            return "escape"
        # Not Escape: hand the character back to the console buffer so the
        # next ``input()`` still receives what the user typed ahead.  A
        # special-key prefix ("\x00"/"\xe0") is pushed back the same way; its
        # second byte is still queued right behind it.
        try:
            self._msvcrt.ungetch(key)
        except Exception:
            self._typed_ahead += key
        return None

    def take_typed_ahead(self) -> str:
        text, self._typed_ahead = self._typed_ahead, ""
        return text


class PosixKeys:
    """Escape detection on POSIX through ``select`` on stdin."""

    def __init__(self, stream: Any = None, select_fn: Any = None) -> None:
        self._stream = stream if stream is not None else sys.stdin
        self._select = select_fn
        self._typed_ahead = ""

    def available(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.isatty())
        except Exception:
            return False

    def _readable(self, timeout: float) -> bool:
        if self._select is not None:
            return bool(self._select(timeout))
        import select  # noqa: PLC0415 - POSIX-only import

        return bool(select.select([self._stream], [], [], timeout)[0])

    def read(self) -> Optional[str]:
        try:
            if not self._readable(0):
                return None
            first = self._stream.read(1)
        except Exception:
            return None
        if not first:
            return None
        if first != "\x1b":
            self._typed_ahead += first
            return None
        # A bare Escape press vs. the start of an escape sequence (arrows,
        # function keys): only the bare one means "stop".
        try:
            followed = self._readable(_SEQUENCE_GRACE_SEC)
            if followed:
                rest = self._stream.read(1)
                self._typed_ahead += first + (rest or "")
                return None
        except Exception:
            return "escape"
        return "escape"

    def take_typed_ahead(self) -> str:
        text, self._typed_ahead = self._typed_ahead, ""
        return text


def default_key_source() -> KeySource:
    """The key source for this platform (no-op when stdin is not a tty)."""
    if os.name == "nt":
        try:
            return WindowsKeys()
        except Exception:
            return _NullKeys()
    try:
        return PosixKeys()
    except Exception:
        return _NullKeys()


_source: Optional[KeySource] = None
#: Set by tests to swap the platform source for a stub.
_source_override: Optional[KeySource] = None


def get_key_source() -> KeySource:
    global _source
    if _source_override is not None:
        return _source_override
    if _source is None:
        _source = default_key_source()
    return _source


def set_key_source(source: Optional[KeySource]) -> None:
    """Replace the key source (tests); ``None`` restores the platform one."""
    global _source_override
    _source_override = source


def take_typed_ahead() -> str:
    """Text buffered by the Escape monitor, to be reused as the next input."""
    try:
        return get_key_source().take_typed_ahead()
    except Exception:
        return ""


class EscapeStopped(Exception):
    """Raised by :class:`EscapeMonitor`'s caller when Escape aborted a turn."""


class EscapeMonitor:
    """Watch the keyboard while one awaitable turn runs; Escape stops it."""

    def __init__(
        self,
        source: Optional[KeySource] = None,
        on_stop: Optional[Callable[[], None]] = None,
        poll_interval: float = POLL_INTERVAL_SEC,
        say: Optional[Callable[[str], None]] = print,
    ) -> None:
        self._source = source
        self._on_stop = on_stop
        self._poll_interval = poll_interval
        self._say = say
        self.stopped = False

    # -- polling -----------------------------------------------------------
    def _poll(self, loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> None:
        source = self._source or get_key_source()
        try:
            key = source.read()
        except Exception:
            key = None
        if key == "escape":
            stop.set()
            return
        if stop.is_set():
            return
        loop.call_later(self._poll_interval, self._poll, loop, stop)

    def _request_stop(self) -> None:
        """Signal the cooperative stop flag the tool loop already honours."""
        self.stopped = True
        if self._on_stop is not None:
            try:
                self._on_stop()
            except Exception:
                pass

    # -- the awaitable wrapper --------------------------------------------
    async def run(self, turn: Awaitable[Any]) -> Any:
        """Await *turn*; return its result, or ``None`` when Escape stopped it.

        The turn is cancelled exactly like Ctrl+C cancels it, so a stopped
        turn never leaves a half-finished tool call running in the background.
        """
        source = self._source or get_key_source()
        try:
            watching = bool(source.available())
        except Exception:
            watching = False
        if not watching:
            return await turn

        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(turn)
        stop = asyncio.Event()
        handle = loop.call_later(self._poll_interval, self._poll, loop, stop)
        waiter = loop.create_task(stop.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            handle.cancel()
            if not waiter.done():
                waiter.cancel()
        if not task.done():
            self._request_stop()
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - abandoned turn
                pass
            if self._say is not None:
                try:
                    self._say(yellow(ESCAPE_STOP_MESSAGE))
                except Exception:
                    pass
            return None
        return task.result()


async def run_with_escape(
    turn: Awaitable[Any],
    *,
    listen: bool = True,
    on_stop: Optional[Callable[[], None]] = None,
    source: Optional[KeySource] = None,
) -> Any:
    """Run one REPL turn, letting a bare Escape stop it (see module docstring).

    ``listen=False`` (e.g. a non-interactive run, or a test harness) simply
    awaits the turn, so callers can keep one code path.
    """
    if not listen:
        return await turn
    monitor = EscapeMonitor(source=source, on_stop=on_stop or _default_stop)
    return await monitor.run(turn)


def _default_stop() -> None:
    """Set the cooperative stop flag the tool loop checks between calls."""
    try:
        from agent_core.commands.base import request_stop

        request_stop()
    except Exception:
        pass


def hint_line() -> str:
    """One-line reminder for the REPL banner/status line."""
    return gray("  Escape stops a running turn; Ctrl+C stops the whole loop.")


__all__ = [
    "ESCAPE_STOP_MESSAGE",
    "EscapeMonitor",
    "EscapeStopped",
    "KeySource",
    "POLL_INTERVAL_SEC",
    "PosixKeys",
    "WindowsKeys",
    "get_key_source",
    "hint_line",
    "run_with_escape",
    "set_key_source",
    "take_typed_ahead",
]
