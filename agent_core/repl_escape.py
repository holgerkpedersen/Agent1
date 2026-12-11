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
* Windows: the console input buffer is inspected as INPUT_RECORDs with
  ``PeekConsoleInputW``, which does NOT consume anything — so type-ahead keeps
  sitting there for the next ``input()``.  Only a real Escape press is taken
  out (and the surrounding records written back).
  ``msvcrt.getwch``/``ungetch`` are deliberately NOT used: ``ungetch`` takes
  one *byte*, feeds the CRT's narrow ``getch`` buffer, and leaves ``kbhit()``
  reporting a byte that ``getwch`` then blocks on forever (a hung poller).
  Measured on this platform, both failure modes are real.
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

#: Virtual-key code of the Escape key in a Windows console key event.
ESCAPE_VK = 0x1B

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


class _WinConsoleRecords:
    """The real Windows console input buffer, read as ``INPUT_RECORD``s.

    ``PeekConsoleInputW`` is NON-DESTRUCTIVE, which is exactly what escape
    detection needs: the poller can look at the queue without stealing the
    user's type-ahead, and only a real Escape press is taken out.

    ``msvcrt.getwch``/``ungetch`` are deliberately unused.  ``ungetch`` takes a
    single *byte* and feeds the CRT's narrow ``getch`` buffer, while
    ``getwch``/``input()`` read the wide one; a pushed-back byte therefore
    leaves ``kbhit()`` reporting a keystroke that ``getwch`` blocks on forever.
    Both failure modes were measured on this platform before this class existed.
    """

    #: ``EventType`` of a key event in a console INPUT_RECORD.
    KEY_EVENT = 0x0001

    def __init__(self, stream: Any = None) -> None:
        import ctypes  # noqa: PLC0415 - platform-only import
        import msvcrt  # noqa: PLC0415

        from ctypes import wintypes  # noqa: PLC0415

        class _KeyEventRecord(ctypes.Structure):
            _fields_ = [
                ("bKeyDown", wintypes.BOOL),
                ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD),
                ("wVirtualScanCode", wintypes.WORD),
                ("UnicodeChar", wintypes.WCHAR),
                ("dwControlKeyState", wintypes.DWORD),
            ]

        class _InputRecord(ctypes.Structure):
            _fields_ = [("EventType", wintypes.WORD), ("Event", _KeyEventRecord)]

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._record_type = _InputRecord
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        source = stream if stream is not None else sys.stdin
        self._handle = wintypes.HANDLE(msvcrt.get_osfhandle(source.fileno()))

    def count(self) -> int:
        """How many records are waiting (0 when the queue is empty)."""
        pending = self._wintypes.DWORD()
        ok = self._kernel32.GetNumberOfConsoleInputEvents(
            self._handle, self._ctypes.byref(pending)
        )
        return int(pending.value) if ok else 0

    def peek(self, limit: int) -> list:
        """The queued records, WITHOUT removing them."""
        if limit <= 0:
            return []
        buffer = (self._record_type * limit)()
        got = self._wintypes.DWORD()
        ok = self._kernel32.PeekConsoleInputW(
            self._handle, buffer, limit, self._ctypes.byref(got)
        )
        if not ok:
            return []
        return [buffer[i] for i in range(got.value)]

    def drain(self, limit: int) -> list:
        """Remove and return up to *limit* records."""
        if limit <= 0:
            return []
        buffer = (self._record_type * limit)()
        got = self._wintypes.DWORD()
        ok = self._kernel32.ReadConsoleInputW(
            self._handle, buffer, limit, self._ctypes.byref(got)
        )
        if not ok:
            return []
        return [buffer[i] for i in range(got.value)]

    def restore(self, records: list) -> None:
        """Push records back into the queue (head first)."""
        if not records:
            return
        batch = (self._record_type * len(records))()
        for index, record in enumerate(records):
            batch[index] = record
        written = self._wintypes.DWORD()
        self._kernel32.WriteConsoleInputW(
            self._handle, batch, len(records), self._ctypes.byref(written)
        )

    def is_escape(self, record: Any) -> bool:
        """True when *record* is a key event for the Escape key.

        Arrow keys and friends arrive as ``\\x00``/``\\xe0`` prefixed records
        with a different virtual-key code, so this is not fooled by them.
        """
        return (
            int(record.EventType) == self.KEY_EVENT
            and int(record.Event.wVirtualKeyCode) == ESCAPE_VK
        )


class WindowsKeys:
    """Escape detection on Windows by peeking the console input buffer.

    ``console`` is injectable so tests can drive it without a real console.
    """

    def __init__(self, console: Any = None, stream: Any = None) -> None:
        self._stream = stream if stream is not None else sys.stdin
        self._console = console
        self._console_failed = False

    def _records(self) -> Any:
        """The console backend, created on first use (``None`` if unusable)."""
        if self._console is not None:
            return self._console
        if self._console_failed:
            return None
        try:
            self._console = _WinConsoleRecords(self._stream)
        except Exception:  # no console handle behind this stream
            self._console_failed = True
            return None
        return self._console

    def available(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        try:
            if not bool(stream.isatty()):
                return False
        except Exception:
            return False
        return self._records() is not None

    def read(self) -> Optional[str]:
        """``"escape"`` for a real Escape press, else ``None``.

        Nothing is consumed unless Escape was actually pressed, so whatever the
        user typed ahead is still waiting for the next ``input()``.
        """
        console = self._records()
        if console is None:
            return None
        try:
            pending = console.count()
            if pending <= 0:
                return None
            queued = console.peek(pending)
            if not any(console.is_escape(record) for record in queued):
                return None
            # Escape is really there: take the queue, drop only the Escape
            # records, and put everything else back in the same order.
            consumed = console.drain(pending)
            console.restore(
                [record for record in consumed if not console.is_escape(record)]
            )
            return "escape"
        except Exception:  # console gone away mid-turn: stop watching
            return None

    def take_typed_ahead(self) -> str:
        """Always "" — the buffer was never touched, so nothing is held here."""
        return ""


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
