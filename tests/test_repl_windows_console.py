"""Real-console coverage for :class:`WindowsKeys` (no injected stub backend).

Why this file exists
--------------------
``tests/test_repl_escape.py`` drives ``WindowsKeys`` through a fake console
object.  That pins the *logic*, but it cannot catch failures the real console
layer produces — and it already could not.  Two measured facts blew up the
previous ``msvcrt.getwch``/``ungetch`` design:

* ``ungetch(str)`` raises ``TypeError`` (it wants exactly one *byte*), so the
  old push-back never worked and type-ahead silently fell into memory.
* ``ungetch(b"q")`` then makes ``kbhit()`` report a keystroke that ``getwch``
  **blocks on forever** — the CRT feeds the narrow ``getch`` buffer while
  ``getwch``/``input()`` read the wide one.  That hung the poller (observed as
  a hang inside ``repl_escape.py``'s ``read``).

So ``WindowsKeys`` now inspects the console queue with ``PeekConsoleInputW``,
which consumes nothing.  Everything below asserts that behaviour against a
real console input buffer, without anything that can block:

``PeekConsoleInputW``, ``WriteConsoleInputW``, ``GetNumberOfConsoleInputEvents``
and ``FlushConsoleInputBuffer`` are all non-blocking.  ``getwch``/``getch`` are
never called — that is what hung the earlier attempt.
"""

from __future__ import annotations

import asyncio
import ctypes
import functools
import sys
from ctypes import wintypes
from typing import Optional

import pytest

from agent_core import repl_escape

pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="real msvcrt console buffer only exists on Windows",
)

_KEY_EVENT = 0x0001
_VK_ESCAPE = 0x1B
_VK_UP = 0x26


class _KeyEvent(ctypes.Structure):
    _fields_ = [
        ("bKeyDown", wintypes.BOOL),
        ("wRepeatCount", wintypes.WORD),
        ("wVirtualKeyCode", wintypes.WORD),
        ("wVirtualScanCode", wintypes.WORD),
        ("UnicodeChar", wintypes.WCHAR),
        ("dwControlKeyState", wintypes.DWORD),
    ]


class _InputRecord(ctypes.Structure):
    _fields_ = [("EventType", wintypes.WORD), ("Event", _KeyEvent)]


class RealConsole:
    """Drives the process's real console input buffer (non-blocking only)."""

    def __init__(self) -> None:
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._stream = None
        self._handle: Optional[int] = None

    def open(self) -> None:
        import msvcrt  # noqa: PLC0415 - the real module under test

        self._stream = open("CONIN$", "r")  # noqa: SIM115 - closed in close()
        self._handle = msvcrt.get_osfhandle(self._stream.fileno())

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
        self._stream = None
        self._handle = None

    @property
    def stream(self):
        return self._stream

    @property
    def _win_handle(self):
        return wintypes.HANDLE(self._handle)

    # -- buffer operations (none of these block) ----------------------------
    def purge(self) -> None:
        self._k32.FlushConsoleInputBuffer(self._win_handle)

    def count(self) -> int:
        pending = wintypes.DWORD()
        self._k32.GetNumberOfConsoleInputEvents(
            self._win_handle, ctypes.byref(pending)
        )
        return int(pending.value)

    def peek(self) -> list:
        size = max(self.count(), 1)
        buffer = (_InputRecord * size)()
        got = wintypes.DWORD()
        ok = self._k32.PeekConsoleInputW(
            self._win_handle, buffer, size, ctypes.byref(got)
        )
        assert ok, f"peek failed (error {ctypes.get_last_error()})"
        return [buffer[i] for i in range(got.value)]

    def inject(self, char: str, *, vk: int = 0x00) -> None:
        record = _InputRecord()
        record.EventType = _KEY_EVENT
        record.Event.bKeyDown = True
        record.Event.wRepeatCount = 1
        record.Event.wVirtualKeyCode = vk
        record.Event.wVirtualScanCode = 0x01
        record.Event.UnicodeChar = char
        written = wintypes.DWORD()
        ok = self._k32.WriteConsoleInputW(
            self._win_handle, ctypes.byref(record), 1, ctypes.byref(written)
        )
        assert ok and written.value == 1, (
            "could not inject into the real console input buffer "
            f"(error {ctypes.get_last_error()})"
        )


@pytest.fixture()
def console():
    """A purged real console buffer, purged again on teardown."""
    real = RealConsole()
    try:
        real.open()
    except OSError as exc:  # no console attached (piped run, CI service)
        pytest.skip(f"no real console input buffer available: {exc}")
    real.purge()
    try:
        yield real
    finally:
        real.purge()
        real.close()


def _real_keys(console) -> repl_escape.WindowsKeys:
    """``WindowsKeys`` backed by the REAL console buffer (no stub anywhere)."""
    return repl_escape.WindowsKeys(stream=console.stream)


# ── the binding and the record reader ─────────────────────────────────────


def test_windows_keys_reaches_the_real_console_buffer(console):
    keys = _real_keys(console)

    assert console.stream.isatty() is True
    assert keys.available() is True, "a real console stream is usable"


def test_the_real_record_reader_peeks_without_consuming(console):
    """The property the whole design rests on: peeking is non-destructive."""
    records = repl_escape._WinConsoleRecords(console.stream)
    console.inject("a", vk=0x41)

    assert records.count() == 1
    first = records.peek(1)
    assert [r.Event.UnicodeChar for r in first] == ["a"]
    assert records.count() == 1, "a peek must not remove anything"
    assert [r.Event.UnicodeChar for r in records.peek(1)] == ["a"]


def test_the_real_record_reader_drains_and_restores(console):
    records = repl_escape._WinConsoleRecords(console.stream)
    for char, vk in (("x", 0x58), ("y", 0x59)):
        console.inject(char, vk=vk)

    taken = records.drain(records.count())
    assert [r.Event.UnicodeChar for r in taken] == ["x", "y"]
    assert records.count() == 0, "drain must remove the records"

    records.restore(taken)
    assert [r.Event.UnicodeChar for r in records.peek(2)] == ["x", "y"]


# ── escape detection against the real buffer ──────────────────────────────


def test_an_empty_real_buffer_reports_nothing_to_read(console):
    keys = _real_keys(console)

    assert console.count() == 0, "the fixture must start empty"
    assert keys.read() is None, "nothing queued is never an Escape"


def test_a_real_escape_press_is_detected_and_consumed(console):
    keys = _real_keys(console)
    console.inject("\x1b", vk=_VK_ESCAPE)

    assert keys.read() == "escape"
    assert console.count() == 0, "the Escape itself must be taken out"


def test_type_ahead_is_never_stolen_by_the_poller(console):
    """The regression: a plain character must stay queued for ``input()``.

    The old design consumed it and tried to push it back with ``ungetch``,
    which either raised (``str``) or left a phantom that blocked the next
    ``getwch``.  Now nothing is consumed at all.
    """
    keys = _real_keys(console)
    console.inject("q", vk=0x51)

    assert keys.read() is None, "a plain character must not stop the turn"
    assert keys.take_typed_ahead() == "", "nothing is held in memory"
    assert console.count() == 1, "the character must still be queued"
    assert [r.Event.UnicodeChar for r in console.peek()] == ["q"]


def test_escape_keeps_the_characters_typed_around_it(console):
    keys = _real_keys(console)
    console.inject("x", vk=0x58)
    console.inject("\x1b", vk=_VK_ESCAPE)
    console.inject("y", vk=0x59)

    assert keys.read() == "escape"

    remaining = [r.Event.UnicodeChar for r in console.peek()]
    assert remaining == ["x", "y"], "the surrounding type-ahead must survive"


def test_a_real_arrow_key_is_not_an_escape(console):
    keys = _real_keys(console)
    console.inject("\x00", vk=_VK_UP)
    console.inject("H", vk=_VK_UP)

    assert keys.read() is None
    assert console.count() == 2, "the arrow key must stay queued"


# ── end to end through the monitor ────────────────────────────────────────


def test_escape_in_the_real_console_stops_a_running_turn(console):
    """A genuinely typed Escape aborts the awaited turn."""

    async def _scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.call_later(
            0.15, functools.partial(console.inject, "\x1b", vk=_VK_ESCAPE)
        )

        async def _slow_turn() -> str:
            await asyncio.sleep(5)
            return "unreachable"

        result = await repl_escape.run_with_escape(
            _slow_turn(), source=_real_keys(console)
        )
        assert result is None, "a stopped turn must not return its result"

    asyncio.run(_scenario())


def test_the_real_buffer_lets_a_quick_turn_finish_untouched(console):
    """No keystroke means no interruption: the turn's value comes back as is."""

    async def _scenario() -> str:
        async def _quick_turn() -> str:
            return "turn-result"

        return await repl_escape.run_with_escape(
            _quick_turn(), source=_real_keys(console)
        )

    assert asyncio.run(_scenario()) == "turn-result"
