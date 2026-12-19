"""Edge-branch characterization for ``agent_core.repl_escape``.

Complements ``tests/test_repl_escape.py`` (the happy paths: Escape detected,
type-ahead preserved, turn cancelled).  This suite drives the DEFENSIVE
branches that keep the REPL alive when the console misbehaves: a console
handle that cannot be opened, a peek/read/restore that fails, a key source that
raises, and a stdin whose ``isatty`` blows up.

Every branch here is a "stay alive" branch: the REPL must degrade to "no
Escape detection" rather than crash the interactive loop.
"""

from __future__ import annotations

import asyncio
import io
import sys
from typing import Any

import pytest

from agent_core import repl_escape


class _Stdin(io.StringIO):
    """StringIO that can claim to be a terminal and can fail ``isatty``."""

    def __init__(self, data: str = "", tty: bool = True, boom: bool = False):
        super().__init__(data)
        self._tty = tty
        self._boom = boom

    def isatty(self) -> bool:
        if self._boom:
            raise OSError("isatty exploded")
        return self._tty


class _BrokenConsole:
    """Console backend whose every syscall fails the way a dead handle does."""

    KEY_EVENT = 0x0001

    def __init__(self, fail: str) -> None:
        self.fail = fail

    def count(self) -> int:
        raise OSError("GetNumberOfConsoleInputEvents failed")

    def peek(self, limit: int) -> list:
        raise OSError("PeekConsoleInputW failed")

    def drain(self, limit: int) -> list:
        raise OSError("ReadConsoleInputW failed")

    def restore(self, records: list) -> None:
        raise OSError("WriteConsoleInputW failed")

    def is_escape(self, record) -> bool:
        raise OSError("is_escape failed")


# ── _NullKeys: the documented "nothing is ever an Escape" fallback ─────────


def test_null_keys_never_reports_availability_or_an_escape():
    keys = repl_escape._NullKeys()
    assert keys.available() is False
    assert keys.read() is None
    assert keys.take_typed_ahead() == ""


# ── _WinConsoleRecords: the record-buffer syscalls ────────────────────────


class _FakeKernel:
    """Minimal kernel32 stand-in: the four console-input calls we make."""

    def __init__(self, ok: bool = True, n: int = 0) -> None:
        self.ok = ok
        self.n = n

    def _fill(self, buffer, got) -> None:
        got._obj.value = self.n if self.ok else 0
        return self.ok

    def GetNumberOfConsoleInputEvents(self, handle, pending):
        pending._obj.value = self.n
        return 1 if self.ok else 0

    def PeekConsoleInputW(self, handle, buffer, limit, got):
        return 1 if self._fill(buffer, got) else 0

    def ReadConsoleInputW(self, handle, buffer, limit, got):
        return 1 if self._fill(buffer, got) else 0

    def WriteConsoleInputW(self, handle, buffer, count, written):
        written._obj.value = count
        return 1 if self.ok else 0


class _FakeWinConsole:
    """A ``_WinConsoleRecords`` with the ctypes plumbing stubbed out.

    The real class needs a Windows console handle, so this exercises its logic
    on any platform by supplying the same ``_kernel32``/``_wintypes`` shape.
    """

    KEY_EVENT = 0x0001

    def __init__(self, ok: bool = True, queued: int = 0) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._kernel32 = _FakeKernel(ok=ok, n=queued)
        self._record_type = _Record
        self._handle = None

    # Bind the real methods under test, not copies of them.
    count = repl_escape._WinConsoleRecords.count
    peek = repl_escape._WinConsoleRecords.peek
    drain = repl_escape._WinConsoleRecords.drain
    restore = repl_escape._WinConsoleRecords.restore
    is_escape = repl_escape._WinConsoleRecords.is_escape


class _Obj:
    """One record, with real int-only fields the real methods read."""

    def __init__(self, vk: int = 0x00, event_type: int = 0x0001) -> None:
        self.EventType = event_type
        self.Event = type("_E", (), {"wVirtualKeyCode": vk, "UnicodeChar": ""})()


class _Buffer:
    """A ctypes-array stand-in: a fixed-length list of placeholder records."""

    def __init__(self, count: int, template: Any) -> None:
        self._slots = [template() for _ in range(count)]

    def __getitem__(self, index):
        return self._slots[index]

    def __setitem__(self, index, value) -> None:
        self._slots[index] = value


class _RecordMeta(type):
    """``_Record * n`` — the ``(Structure * n)()`` allocation shape."""

    def __mul__(cls, count: int):
        return lambda: _Buffer(count, cls)


class _Record(metaclass=_RecordMeta):
    """Stand-in for the ctypes Structure: indexable and assignable."""

    def __init__(self) -> None:
        self._event_type = 0x0001
        self.Event = _Obj().Event

    def __getitem__(self, index):
        return _Obj()

    def __setitem__(self, index, value):
        pass


def test_win_console_count_reads_the_pending_event_number():
    console = _FakeWinConsole(ok=True, queued=3)
    assert console.count() == 3


def test_win_console_count_is_zero_when_the_call_fails():
    console = _FakeWinConsole(ok=False, queued=3)
    assert console.count() == 0


def test_win_console_peek_and_drain_return_nothing_for_a_zero_limit():
    console = _FakeWinConsole(ok=True, queued=3)
    assert console.peek(0) == []
    assert console.drain(0) == []
    assert console.peek(-1) == []
    assert console.drain(-1) == []


def test_win_console_peek_and_drain_return_nothing_when_the_call_fails():
    console = _FakeWinConsole(ok=False, queued=2)
    assert console.peek(2) == []
    assert console.drain(2) == []


def test_win_console_restore_ignores_an_empty_batch():
    console = _FakeWinConsole(ok=True)
    assert console.restore([]) is None


def test_win_console_restore_writes_the_records_back():
    console = _FakeWinConsole(ok=True)
    assert console.restore([_Obj(), _Obj()]) is None


def test_win_console_is_escape_matches_only_a_key_event_for_the_escape_vk():
    console = _FakeWinConsole(ok=True)
    assert console.is_escape(_Obj(vk=repl_escape.ESCAPE_VK)) is True
    assert console.is_escape(_Obj(vk=0x41)) is False
    # A non-key event (e.g. a mouse event) is never an Escape press.
    assert console.is_escape(_Obj(vk=repl_escape.ESCAPE_VK, event_type=0x0002)) is False


# ── WindowsKeys: the degraded paths ───────────────────────────────────────


def test_windows_keys_warns_nothing_and_reports_no_escape_without_a_console():
    """No console handle behind stdin -> read() is a safe None, once."""
    keys = repl_escape.WindowsKeys(stream=_Stdin())
    with pytest.MonkeyPatch.context() as mp:
        def _boom(_stream):
            raise OSError("no console handle")

        mp.setattr(repl_escape, "_WinConsoleRecords", _boom)
        assert keys.read() is None
        # Second call takes the cached-failure early return.
        assert keys._records() is None


def test_windows_keys_available_is_false_when_the_stream_is_none():
    keys = repl_escape.WindowsKeys(console=_FakeWinConsole())
    keys._stream = None
    assert keys.available() is False


def test_windows_keys_available_is_false_when_isatty_raises():
    keys = repl_escape.WindowsKeys(console=_FakeWinConsole(), stream=_Stdin(boom=True))
    assert keys.available() is False


def test_windows_keys_read_returns_none_when_the_console_vanishes():
    keys = repl_escape.WindowsKeys(
        console=_BrokenConsole("count"), stream=_Stdin()
    )
    assert keys.read() is None


def test_windows_keys_read_returns_none_when_only_peek_fails():
    class _PeekFails(_BrokenConsole):
        def count(self) -> int:
            return 1

    keys = repl_escape.WindowsKeys(console=_PeekFails("peek"), stream=_Stdin())
    assert keys.read() is None


def test_windows_keys_take_typed_ahead_is_always_empty():
    """The Windows path never consumes type-ahead, so nothing is held."""
    keys = repl_escape.WindowsKeys(console=_FakeWinConsole(), stream=_Stdin())
    assert keys.take_typed_ahead() == ""


# ── PosixKeys: the degraded paths ─────────────────────────────────────────


def test_posix_keys_available_is_false_without_a_stream():
    keys = repl_escape.PosixKeys(stream=_Stdin(), select_fn=lambda _t: False)
    keys._stream = None  # the constructor defaults None to sys.stdin
    assert keys.available() is False


def test_posix_keys_readable_uses_the_real_select_module(monkeypatch):
    """Without an injected select_fn the module's own ``select`` is used."""
    import types

    calls = []

    def _select(readable, _w, _x, timeout):
        calls.append(timeout)
        return [readable]

    fake = types.ModuleType("select")
    fake.select = _select
    monkeypatch.setitem(sys.modules, "select", fake)

    keys = repl_escape.PosixKeys(stream=_Stdin("\x1b"), select_fn=None)
    assert keys._readable(0.05) is True
    assert calls == [0.05]


def test_posix_keys_available_is_false_when_isatty_raises():
    keys = repl_escape.PosixKeys(stream=_Stdin(boom=True), select_fn=lambda _t: False)
    assert keys.available() is False


def test_posix_keys_available_follows_isatty():
    assert repl_escape.PosixKeys(
        stream=_Stdin(tty=True), select_fn=lambda _t: False
    ).available() is True
    assert repl_escape.PosixKeys(
        stream=_Stdin(tty=False), select_fn=lambda _t: False
    ).available() is False


def test_posix_keys_read_returns_none_when_nothing_is_readable():
    keys = repl_escape.PosixKeys(stream=_Stdin("\x1b"), select_fn=lambda _t: False)
    assert keys.read() is None


def test_posix_keys_read_returns_none_when_the_stream_read_raises():
    class _Exploding(_Stdin):
        def read(self, n: int = -1) -> str:
            raise OSError("stdin closed")

    keys = repl_escape.PosixKeys(stream=_Exploding(), select_fn=lambda _t: True)
    assert keys.read() is None


def test_posix_keys_read_returns_none_on_end_of_input():
    keys = repl_escape.PosixKeys(stream=_Stdin(""), select_fn=lambda _t: True)
    assert keys.read() is None


def test_posix_keys_buffers_an_ordinary_typed_character():
    keys = repl_escape.PosixKeys(stream=_Stdin("q"), select_fn=lambda _t: True)
    assert keys.read() is None
    assert keys.take_typed_ahead() == "q"
    assert keys.take_typed_ahead() == "", "take drains the buffer"


def test_posix_keys_escape_followed_by_a_probe_error_still_stops():
    """A grace-probe failure after a lone ESC counts as a real Escape press."""

    def _select(_timeout):
        return True  # first probe: the ESC byte is there

    keys = repl_escape.PosixKeys(stream=_Stdin("\x1b"), select_fn=_select)

    # The second probe (the sequence grace) raises.
    calls = {"n": 0}

    def _select2(timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return True
        raise OSError("select failed")

    keys._select = _select2
    assert keys.read() == "escape"


# ── default_key_source: never let a platform failure escape ───────────────


def test_default_key_source_falls_back_to_null_keys_on_windows(monkeypatch):
    monkeypatch.setattr(repl_escape.os, "name", "nt")

    def _boom(*_a, **_k):
        raise OSError("no console")

    monkeypatch.setattr(repl_escape, "WindowsKeys", _boom)
    assert isinstance(repl_escape.default_key_source(), repl_escape._NullKeys)


def test_default_key_source_falls_back_to_null_keys_on_posix(monkeypatch):
    monkeypatch.setattr(repl_escape.os, "name", "posix")

    def _boom(*_a, **_k):
        raise OSError("no tty layer")

    monkeypatch.setattr(repl_escape, "PosixKeys", _boom)
    assert isinstance(repl_escape.default_key_source(), repl_escape._NullKeys)


def test_default_key_source_returns_the_platform_source(monkeypatch):
    monkeypatch.setattr(repl_escape.os, "name", "posix")
    assert isinstance(repl_escape.default_key_source(), repl_escape.PosixKeys)


# ── take_typed_ahead: a broken source yields "" instead of raising ────────


def test_take_typed_ahead_swallows_a_raising_source():
    class _Raising:
        def available(self) -> bool:
            return True

        def read(self):
            return None

        def take_typed_ahead(self) -> str:
            raise OSError("source died")

    repl_escape.set_key_source(_Raising())
    try:
        assert repl_escape.take_typed_ahead() == ""
    finally:
        repl_escape.set_key_source(None)


# ── EscapeMonitor: polling and shutdown branches ──────────────────────────


def test_poll_treats_a_raising_source_as_no_keypress():
    """A dead key source must never crash the event loop call_later chain."""
    source = _RaisingSource()
    monitor = repl_escape.EscapeMonitor(source=source, poll_interval=0.001)

    loop = asyncio.new_event_loop()
    try:
        stop = asyncio.Event()
        monitor._poll(loop, stop)
        assert stop.is_set() is False, "an error is not an Escape press"
    finally:
        loop.close()


def test_poll_stops_polling_once_the_stop_event_is_set():
    source = _RaisingSource(read_value="escape")
    monitor = repl_escape.EscapeMonitor(source=source, poll_interval=0.001)

    loop = asyncio.new_event_loop()
    try:
        stop = asyncio.Event()
        stop.set()
        monitor._poll(loop, stop)
        # No further poll was scheduled: the loop has nothing pending.
        assert source.reads == 1
    finally:
        loop.close()


def test_poll_does_not_reschedule_when_stop_is_set_without_escape():
    """A non-escape key must not restart polling once a stop is pending."""

    class _NoEscape:
        def __init__(self) -> None:
            self.reads = 0

        def available(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            return None

        def take_typed_ahead(self) -> str:
            return ""

    source = _NoEscape()
    monitor = repl_escape.EscapeMonitor(source=source, poll_interval=0.001)

    loop = asyncio.new_event_loop()
    try:
        stop = asyncio.Event()
        stop.set()
        monitor._poll(loop, stop)
        assert source.reads == 1
        # Nothing was scheduled on the loop: no pending timers remain.
        assert not loop._scheduled  # noqa: SLF001 - proves no re-poll happened
    finally:
        loop.close()


def test_request_stop_swallows_a_raising_on_stop_callback():
    def _boom():
        raise RuntimeError("callback exploded")

    monitor = repl_escape.EscapeMonitor(source=_RaisingSource(), on_stop=_boom)
    monitor._request_stop()
    assert monitor.stopped is True


def test_monitor_run_skips_watching_when_available_raises():
    """available() raising means "cannot watch" — the turn just runs."""

    class _NoAvailable:
        def available(self) -> bool:
            raise OSError("isatty blew up")

        def read(self):
            return None

        def take_typed_ahead(self) -> str:
            return ""

    async def _scenario() -> str:
        async def _turn() -> str:
            return "unwatched-result"

        monitor = repl_escape.EscapeMonitor(source=_NoAvailable())
        return await monitor.run(_turn())

    assert asyncio.run(_scenario()) == "unwatched-result"


def test_monitor_say_failure_does_not_crash_the_stopped_turn():
    """A broken console writer must not turn the Escape notice into a crash."""

    async def _scenario() -> None:
        async def _slow() -> None:
            await asyncio.sleep(5)

        def _bad_say(_text: str) -> None:
            raise OSError("console gone")

        monitor = repl_escape.EscapeMonitor(
            source=_ScriptedSource(),
            poll_interval=0.001,
            say=_bad_say,
        )
        assert await monitor.run(_slow()) is None

    asyncio.run(_scenario())


class _RaisingSource:
    """Key source whose ``read`` raises — the poller must swallow it."""

    def __init__(self, read_value=None) -> None:
        self.reads = 0
        self._read_value = read_value

    def available(self) -> bool:
        return True

    def read(self):
        self.reads += 1
        if self._read_value is None:
            raise OSError("keyboard backend died")
        return self._read_value

    def take_typed_ahead(self) -> str:
        return ""


class _ScriptedSource:
    """Key source that reports Escape on the first poll."""

    def available(self) -> bool:
        return True

    def read(self):
        return "escape"

    def take_typed_ahead(self) -> str:
        return ""


# ── _default_stop: the cooperative stop flag ──────────────────────────────


def test_default_stop_sets_the_shared_stop_flag():
    from agent_core.commands import base

    base.clear_stop()
    try:
        repl_escape._default_stop()
        assert base.stop_requested() is True
    finally:
        base.clear_stop()


def test_default_stop_swallows_an_import_failure(monkeypatch):
    """A broken commands package must not break the Escape path."""
    monkeypatch.setitem(sys.modules, "agent_core.commands.base", None)
    repl_escape._default_stop()  # must not raise
