"""Terminal line editing and command history for the interactive REPL.

Why this module exists
----------------------
The REPL used to read every line with the bare ``input()`` builtin.  Without
the ``readline`` module the terminal stays in canonical mode, so:

* the up arrow does NOT recall the previous command,
* the left/right arrows do NOT move the cursor,
* the raw escape bytes end up inside the command text - the agent then tries
  to run a command made of ``\\x1b[A``.

Importing ``readline`` is what fixes all three: the module hooks the
built-in ``input()`` so every reader in the process (the REPL, the command
prompts, the paste reader) gets line editing.

``readline`` is part of the standard library on POSIX.  On Windows it is
usually missing, so every entry point degrades gracefully and the REPL keeps
working with plain ``input()``.

History storage
---------------
The recall history lives in ``<workspace>/.agent_history`` - one command per
line.  It holds the user's own commands (which may mention file names or
tokens), so it is git-ignored and never committed.

This module lives at the ``agent_core`` root (not under ``agent_core.cli``)
because both the CLI layer and the command layer use it: the CLI layer starts
it, and the command layer suspends it while reading pasted text.  Keeping it
neutral avoids a ``cli`` <-> ``commands`` import cycle.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

#: File name (inside the workspace) that holds the recall history.
HISTORY_FILENAME = ".agent_history"

#: Upper bound for the in-memory history (oldest entries are dropped).
MAX_HISTORY_ENTRIES = 1000

# Module state: whether line editing is on, and where the history lives.
_state: dict[str, Any] = {
    "enabled": False,
    "workspace": None,
    "path": None,
    "commands": (),
}

#: Characters that end a path token (so completion sees the whole argument).
_PATH_BREAK_CHARS = " \t\n\"'"

#: Upper bound on the paths scanned per completion request, so a huge
#: directory cannot stall the prompt.
MAX_COMPLETION_ENTRIES = 500


def _readline() -> Any | None:
    """Return the ``readline`` module, or None when it is unavailable."""
    try:
        import readline
    except ImportError:
        return None
    return readline


def history_path(workspace: str | Path | None = None) -> Path | None:
    """Return the recall-history path for the active session/workspace."""
    from agent_core.session.context import (
        current_paths,
        current_session_id,
        is_active,
    )

    if is_active() and current_session_id() != "default":
        return current_paths().line_history_path
    if workspace is None:
        workspace = _state.get("workspace")
    if not workspace:
        return None
    return Path(workspace) / HISTORY_FILENAME


def is_enabled() -> bool:
    """True when line editing is active in this process."""
    return bool(_state.get("enabled"))


def _history_items(readline: Any) -> list[str]:
    """Return the current history entries as a list of strings."""
    try:
        length = readline.get_current_history_length()
    except Exception:
        return []
    items: list[str] = []
    for index in range(length):
        try:
            item = readline.get_history_item(index + 1)
        except Exception:
            continue
        if item is None:
            continue
        items.append(item if isinstance(item, str) else str(item))
    return items


def _load_history(path: Path) -> None:
    """Add the persisted history entries that are not in memory yet."""
    readline = _readline()
    if readline is None:
        return
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    known = set(_history_items(readline))
    for line in raw.splitlines():
        if not line.strip() or line in known:
            continue
        known.add(line)
        try:
            readline.add_history(line)
        except Exception:
            pass


def _iter_dir(prefix_path: str, cwd: Path) -> list[str]:
    """Return sorted ``os.listdir`` entries for a completion prefix.

    ``prefix_path`` is the part of the token before the last separator; an
    empty value means the current directory.  A trailing separator is kept so
    the caller can rebuild the path verbatim.
    """
    base = cwd / prefix_path if prefix_path else cwd
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        return []
    return entries[:MAX_COMPLETION_ENTRIES]


def completion_matches(
    text: str,
    commands: Sequence[str] = (),
    cwd: str | Path | None = None,
) -> list[str]:
    """Candidates for the token that ends at ``text``.

    Pure so it can be tested without a terminal:

    * the first token completes against command names (``rea<TAB>`` ->
      ``read``); a unique prefix result gets a trailing space so the next
      keystroke starts the argument;
    * later tokens complete against workspace paths (``read agent_core/li<TAB>``
      -> ``read agent_core/line_editing.py``); directories get a trailing
      separator and are not followed by a space.

    Returns an empty list when nothing matches.
    """
    if not text:
        return []
    root = Path(cwd) if cwd is not None else Path.cwd()

    # The token being completed, and everything before it on the line.
    cut = max(text.rfind(ch) for ch in _PATH_BREAK_CHARS) + 1
    head, token = text[:cut], text[cut:]
    if not token and not head.strip():
        return []

    is_first_token = not head.strip()

    if is_first_token:
        names = [name for name in commands if name.startswith(token)]
        if not names:
            return []
        if len(names) == 1 and names[0] == token:
            return [head + names[0] + " "]
        if len(names) == 1:
            return [head + names[0] + " "]
        return [head + name for name in names]

    # Argument position: complete a path relative to the workspace root.
    sep_index = max(token.rfind("/"), token.rfind(os.sep))
    dir_part, stem = token[: sep_index + 1], token[sep_index + 1 :]
    # Keep the separator style the user is already typing.
    separator = "/" if "/" in token else os.sep
    entries = _iter_dir(dir_part, root)
    matches: list[str] = []
    for entry in entries:
        if not entry.startswith(stem):
            continue
        if entry.startswith(".") and not stem.startswith("."):
            continue
        candidate = head + dir_part + entry
        target = root / dir_part / entry
        # A directory keeps the word open so the next TAB descends into it;
        # a file ends the word with a space so the next keystroke is new.
        matches.append(candidate + (separator if target.is_dir() else " "))
    return matches[:MAX_COMPLETION_ENTRIES]


def _completer(text: str, state: int) -> str | None:
    """``readline`` completer: serve the cached match list by index."""
    cached = _state.get("matches")
    if state == 0 or cached is None:
        cached = completion_matches(
            text,
            _state.get("commands") or (),
            _state.get("workspace"),
        )
        _state["matches"] = cached
    if state < len(cached):
        return cached[state]
    return None


def set_command_names(commands: Sequence[str]) -> None:
    """Tell the completer which REPL commands exist (called by the CLI)."""
    _state["commands"] = tuple(sorted(str(name) for name in commands))
    _state["matches"] = None


def enable(workspace: str | Path | None = None) -> bool:
    """Turn on terminal line editing and load the saved history.

    Returns True when line editing is active, False when ``readline`` is not
    available (the REPL then keeps working with plain ``input()``).
    """
    readline = _readline()
    if readline is None:
        return False

    _state["enabled"] = True
    if workspace is not None:
        _state["workspace"] = str(workspace)

    path = history_path(workspace)
    if path is not None:
        _state["path"] = path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.touch()
        except OSError:
            pass
        _load_history(path)

    try:
        readline.set_history_length(MAX_HISTORY_ENTRIES)
    except Exception:
        pass
    _install_completer(readline)
    return True


def _install_completer(readline: Any) -> None:
    """Hook the completer and the TAB key into ``readline``.

    TAB inserts a literal tab on a terminal, so binding it to ``complete`` is
    what makes completion reachable at all.  A readline build without
    ``parse_and_bind`` (libedit) still gets the completer through
    ``set_completer``.
    """
    try:
        readline.set_completer(_completer)
        readline.set_completer_delims(_PATH_BREAK_CHARS)
    except Exception:  # pragma: no cover - completer is optional
        return
    bindings = ("tab: complete", r'"\t": complete')
    for binding in bindings:
        try:
            readline.parse_and_bind(binding)
        except Exception:
            continue


def save_history(workspace: str | Path | None = None) -> bool:
    """Persist the recall history to ``<workspace>/.agent_history``.

    Only single-line entries are stored: a multi-line entry (a pasted block)
    would be written unescaped and read back as several separate commands.
    Returns True when the history was written.
    """
    readline = _readline()
    if readline is None:
        return False
    path = history_path(workspace)
    if path is None:
        return False
    entries = [
        item for item in _history_items(readline) if item.strip() and "\n" not in item
    ]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(entry + "\n" for entry in entries),
            encoding="utf-8",
        )
    except OSError:
        return False
    return True


@contextmanager
def suspend_history() -> Iterator[bool]:
    """Stop ``input()`` from recording lines while reading pasted text.

    The paste reader consumes one line per ``input()`` call, so a pasted
    block would otherwise fill the recall history with its lines.  Yields
    True when the suspension is in effect.
    """
    readline = _readline()
    if readline is None or not hasattr(readline, "set_auto_history"):
        yield False
        return
    try:
        readline.set_auto_history(False)
    except Exception:
        yield False
        return
    try:
        yield True
    finally:
        try:
            readline.set_auto_history(True)
        except Exception:
            pass
