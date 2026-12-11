"""Regression tests for Escape-to-stop in the interactive REPL chat loop.

The dashboard page (``static/chat.html``) has always treated a bare Escape as
"stop waiting for this answer".  These tests pin the equivalent for the REPL
loop (`agent_core.repl_escape`), which is what ``python agent.py --workspace
... --session tester`` actually runs.
"""

from __future__ import annotations

import asyncio
import io

from agent_core import repl_escape


class _FakeStdin(io.StringIO):
    """StringIO that can claim to be (or not be) a terminal."""

    def __init__(self, data: str = "", tty: bool = True) -> None:
        super().__init__(data)
        self._tty = tty

    def isatty(self) -> bool:  # noqa: D102 - simple stub
        return self._tty


class _FakeRecord:
    """One console INPUT_RECORD: only the fields the poller looks at."""

    KEY_EVENT = 0x0001

    def __init__(self, char: str = "", vk: int = 0x00, event_type: int = 0x0001):
        self.EventType = event_type
        self.Event = type("_Event", (), {"wVirtualKeyCode": vk, "UnicodeChar": char})()


def _key(char: str, vk: int = 0x00) -> _FakeRecord:
    """A key-down record for *char* (no key-up, as type-ahead really looks)."""
    return _FakeRecord(char, vk)


def _escape_key() -> _FakeRecord:
    return _FakeRecord("\x1b", vk=repl_escape.ESCAPE_VK)


class _FakeConsole:
    """Stand-in for the real console input buffer (``_WinConsoleRecords``).

    Mirrors the measured contract of the Win32 calls: ``peek`` does NOT consume,
    ``drain`` removes, ``restore`` puts records back at the head of the queue.
    """

    def __init__(self, records: list) -> None:
        self.records = list(records)
        self.drained: list = []

    def count(self) -> int:
        return len(self.records)

    def peek(self, limit: int) -> list:
        return list(self.records[:limit])

    def drain(self, limit: int) -> list:
        taken, self.records = self.records[:limit], self.records[limit:]
        self.drained.extend(taken)
        return taken

    def restore(self, records: list) -> None:
        self.records = list(records) + self.records

    def is_escape(self, record) -> bool:
        return (
            int(record.EventType) == _FakeRecord.KEY_EVENT
            and int(record.Event.wVirtualKeyCode) == repl_escape.ESCAPE_VK
        )


class _ScriptedSource:
    """Key source that reports Escape after *after* polls."""

    def __init__(self, after: int = 0) -> None:
        self.polls = 0
        self._after = after

    def available(self) -> bool:
        return True

    def read(self):
        self.polls += 1
        return "escape" if self.polls > self._after else None

    def take_typed_ahead(self) -> str:
        return ""


# ── platform key sources ────────────────────────────────────────────────────


def test_windows_escape_is_detected_as_escape():
    keys = repl_escape.WindowsKeys(
        console=_FakeConsole([_escape_key()]), stream=_FakeStdin()
    )
    assert keys.read() == "escape"


def test_windows_non_escape_char_is_left_in_the_console_buffer():
    """Type-ahead must survive: peeking cannot steal what the user typed."""
    console = _FakeConsole([_key("q", vk=0x51)])
    keys = repl_escape.WindowsKeys(console=console, stream=_FakeStdin())

    assert keys.read() is None
    assert [r.Event.UnicodeChar for r in console.records] == ["q"], (
        "the queued character must still be there for the next input()"
    )
    assert console.drained == [], "nothing may be consumed when it is not Escape"
    assert keys.take_typed_ahead() == "", "the buffer was untouched, so nothing held"


def test_windows_escape_removes_only_the_escape_and_keeps_type_ahead():
    console = _FakeConsole([_key("x", vk=0x58), _escape_key(), _key("y", vk=0x59)])
    keys = repl_escape.WindowsKeys(console=console, stream=_FakeStdin())

    assert keys.read() == "escape"
    assert [r.Event.UnicodeChar for r in console.records] == ["x", "y"], (
        "the characters typed around the Escape must be preserved, in order"
    )


def test_windows_arrow_key_prefix_is_not_an_escape():
    """``\\x00``/``\\xe0`` prefixed special keys must not read as Escape."""
    console = _FakeConsole(
        [_key("\x00", vk=0x26), _key("H", vk=0x26)]  # Up arrow
    )
    keys = repl_escape.WindowsKeys(console=console, stream=_FakeStdin())

    assert keys.read() is None
    assert len(console.records) == 2, "the arrow key must stay queued"


def test_windows_source_is_unavailable_without_a_tty():
    keys = repl_escape.WindowsKeys(
        console=_FakeConsole([]), stream=_FakeStdin(tty=False)
    )
    assert keys.available() is False


def test_posix_lone_escape_stops_the_turn():
    # A real terminal has the ESC byte and nothing after it: the first
    # readability probe is true, the sequence-grace probe is false.
    probes = iter([True, False])
    keys = repl_escape.PosixKeys(
        stream=_FakeStdin("\x1b"), select_fn=lambda _t: next(probes)
    )
    assert keys.read() == "escape"


def test_posix_arrow_key_sequence_is_buffered_not_treated_as_escape():
    calls = {"n": 0}

    def _select(_timeout):
        calls["n"] += 1
        return True  # the ESC is followed by more bytes -> arrow key

    keys = repl_escape.PosixKeys(stream=_FakeStdin("\x1b[A"), select_fn=_select)
    assert keys.read() is None
    assert keys.take_typed_ahead() == "\x1b["


# ── the awaitable wrapper ──────────────────────────────────────────────────


def test_escape_cancels_the_running_turn_and_keeps_the_session():
    stopped: list[bool] = []

    async def _scenario() -> None:
        finished = asyncio.Event()

        async def _slow_turn() -> str:
            try:
                await asyncio.sleep(5)
            finally:
                finished.set()
            return "unreachable"

        result = await repl_escape.run_with_escape(
            _slow_turn(),
            source=_ScriptedSource(after=0),
            on_stop=lambda: stopped.append(True),
        )
        assert result is None
        assert finished.is_set(), "a stopped turn must not keep running"

    asyncio.run(_scenario())
    assert stopped == [True], "the cooperative stop flag must be requested"


def test_a_completed_turn_returns_its_result_untouched():
    async def _scenario() -> str:
        async def _quick_turn() -> str:
            return "turn-result"

        return await repl_escape.run_with_escape(
            _quick_turn(), source=_ScriptedSource(after=10_000)
        )

    assert asyncio.run(_scenario()) == "turn-result"


def test_listen_false_just_awaits_the_turn():
    async def _scenario() -> str:
        async def _turn() -> str:
            return "ok"

        return await repl_escape.run_with_escape(_turn(), listen=False)

    assert asyncio.run(_scenario()) == "ok"


def test_stopping_reports_the_escape_message(capsys):
    async def _scenario() -> None:
        async def _slow() -> None:
            await asyncio.sleep(5)

        await repl_escape.run_with_escape(_slow(), source=_ScriptedSource(after=0))

    asyncio.run(_scenario())
    assert "Escape" in capsys.readouterr().out


# ── the REPL gate ──────────────────────────────────────────────────────────


def test_escape_gate_is_off_when_display_env_disables_it(monkeypatch):
    from agent_core.cli import interactive

    monkeypatch.setenv("AGENT_REPL_ESCAPE", "0")
    assert interactive._escape_hint_enabled() is False


def test_escape_gate_follows_tty_state(monkeypatch):
    from agent_core.cli import interactive

    monkeypatch.delenv("AGENT_REPL_ESCAPE", raising=False)
    monkeypatch.setattr(interactive.sys, "stdin", _FakeStdin(tty=False))
    assert interactive._escape_hint_enabled() is False
    monkeypatch.setattr(interactive.sys, "stdin", _FakeStdin(tty=True))
    assert interactive._escape_hint_enabled() is True


def test_repl_chat_turn_goes_through_the_escape_monitor():
    """The chat path must run the turn under the monitor, not call it bare.

    ``run_interactive`` imports the helper lazily inside the chat branch, so
    this asserts the wiring in the real source rather than in a copy of it.
    """
    import inspect

    from agent_core.cli import interactive

    source = inspect.getsource(interactive.run_interactive)
    assert "run_with_escape(" in source, "chat turn must go through the monitor"
    assert "agent.chat_nlp(user_input)" in source
    # The monitored call is the one that receives the turn.
    assert source.index("run_with_escape(") < source.index(
        "agent.chat_nlp(user_input)"
    )


def test_hint_line_mentions_escape():
    assert "Escape" in repl_escape.hint_line()


def test_set_key_source_override_round_trip():
    stub = _ScriptedSource()
    try:
        repl_escape.set_key_source(stub)
        assert repl_escape.get_key_source() is stub
    finally:
        repl_escape.set_key_source(None)
    assert not isinstance(repl_escape.get_key_source(), type(stub))
