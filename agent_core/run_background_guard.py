r"""Refuse an UNBOUNDED background launch from the ``run`` tool.

Kanban card ``670dfe8d8d1a40b988e60bf5c3e548f8`` ("Decision on starting a
listener"): the model ran

    cd C:\Dev\Kanban && start /b python -m src.agent1.app
        > data\agent1-app.log 2>&1 & echo started

and the machine "stood still for 8 hours".  Two properties of that line cause
it, and neither is visible to the model at decision time:

* **The kill cannot reach it.**  ``start /b`` (and a POSIX ``&``) leaves a
  detached child in its own process group.  The run tool kills the process
  tree it started when the timeout expires; a detached grandchild is not in
  that tree, so the tool reports "started" and returns while the listener
  keeps running.
* **The output pipe never closes.**  The run tool captures the child's
  stdout/stderr through pipes.  A detached grandchild *inherits* those pipe
  handles, so the pipe never reaches EOF and the next reader waits on it for
  as long as the process lives.

This agent has no managed background jobs (subagents are the only isolated
workers), so there is no safe shape for "start a server and carry on".  The
safe shape is always a BOUNDED one: run the process in the foreground under
the tool's own timeout, or use the shell's waiting form (``start /wait``,
``Start-Process -Wait``) so the tool still owns and can kill it.

The decision therefore happens here, at execution time, rather than relying on
the model to have read the system prompt.  The scan is deliberately NARROW -
only a launch with no bound at all is refused:

============================  ==========================================
refused                       still allowed
============================  ==========================================
``start /b python app.py``    ``start /wait python app.py``
``python app.py &``           ``python app.py`` (the tool kills it)
``nohup python app.py``       ``timeout 30 python app.py`` (POSIX)
``Start-Process py app.py``   ``Start-Process py app.py -Wait``
``echo hi && python app.py``  ``a & b`` inside a quoted string
============================  ==========================================

Quoted text is blanked before scanning, so ``echo "a & b"`` and a URL query
string (``?page=1&size=2``) are never mistaken for a launch.  Redirecting with
``2>&1`` or ``&>`` is not backgrounding and is not flagged.

A separate module (not part of ``security/allowlist.py``) on purpose: the
destructive block-list owns "this command is dangerous", this owns "this
command outlives the turn".  Keeping them apart keeps the security module's
tested contract untouched.
"""

from __future__ import annotations

import re

#: ``start`` flags that mark a detached launch; ``/wait`` is the only bounded.
_START_DETACH_FLAGS = ("/b", "/min", "/max", "/i", "/node")

#: Commands whose whole purpose is to detach the process from this turn.
_DETACHERS = ("nohup", "disown", "setsid", "start-job")

#: Refusal text handed back to the model.  It states the failure mode, the
#: bounded replacement for this platform, and the case it must escalate.
_LISTENER_REFUSAL = (
    "Error: refused to start an UNBOUNDED background process:\n  {command}\n"
    "Why: {why}\n"
    "A detached process outlives this turn - the run tool's timeout kill "
    "cannot reach it, and it inherits the tool's output pipe, so a later read "
    "can block until it exits. That is how a server started without a timeout "
    "froze a machine for 8 hours (Kanban card 670dfe8d).\n"
    "This agent has no managed background jobs. Launch it BOUNDED:\n"
    "- run it in the FOREGROUND with an explicit small `timeout`, so the tool "
    "kills the whole process tree when it expires;\n"
    "- cmd.exe: `start /wait <cmd>` waits, so the tool still owns the child;\n"
    "- PowerShell: `Start-Process <cmd> -Wait -PassThru`.\n"
    "If the user genuinely needs a long-lived daemon, STOP and ask them to "
    "start it outside the agent, and say why."
)


def _strip_quoted(command: str) -> str:
    """Return *command* with quoted spans blanked out (quotes included).

    Both quote styles are honoured; an unbalanced quote swallows the rest,
    which errs toward FEWER refusals rather than a false alarm.
    """
    out: list[str] = []
    quote: str | None = None
    for ch in command:
        if quote is None:
            if ch in "\"'":
                quote = ch
                out.append(" ")
            else:
                out.append(ch)
        elif ch == quote:
            quote = None
            out.append(" ")
        else:
            out.append(" ")
    return "".join(out)


def _split_statements(text: str) -> list[tuple[str, str]]:
    """Split *text* into ``(statement, terminator)`` pairs.

    Terminators are ``"&&"``, ``"||"``, ``";"``, ``"|"``, ``"&"``, ``"\\n"``,
    or ``""`` for a final unterminated statement.  ``2>&1``, ``>&`` and ``&>``
    are redirections, not separators, so their ``&`` stays inside the
    statement.
    """
    pairs: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        pair = text[i : i + 2]
        if pair in ("&&", "||"):
            pairs.append(("".join(buf), pair))
            buf = []
            i += 2
            continue
        if ch == "&":
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < length else ""
            if prev == ">" or nxt == ">":
                buf.append(ch)  # 2>&1 / >& / &> : redirection, not background
                i += 1
                continue
            pairs.append(("".join(buf), "&"))
            buf = []
            i += 1
            continue
        if ch in ";|\n":
            pairs.append(("".join(buf), ch))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    pairs.append(("".join(buf), ""))
    return pairs


def _first_token(statement: str) -> str:
    """Return the lower-cased executable token of *statement*.

    Skips leading flags and POSIX ``VAR=value`` prefixes, so ``FOO=1 start /b
    x`` is judged on ``start``.
    """
    for raw in statement.split():
        token = raw.strip("\"'").lower()
        if not token or token.startswith("-"):
            continue
        if re.fullmatch(r"[a-z_][a-z0-9_]*=.*", token):
            continue
        return token
    return ""


def _statement_reason(statement: str, terminator: str) -> str | None:
    """Return why this one statement launches an unbound process, or ``None``."""
    token = _first_token(statement)
    low = statement.lower()
    if token == "start":
        if "/wait" in low:
            return None
        return (
            "`start` without `/wait` puts the process in its own group, "
            "outside the tree the run tool can kill"
        )
    if token == "start-process":
        if "-wait" in low:
            return None
        return (
            "`Start-Process` without `-Wait` returns immediately and leaves "
            "the child outside the tree the run tool can kill"
        )
    if token in _DETACHERS:
        return (
            f"`{token}` deliberately detaches the process, so nothing in this "
            "turn can stop it"
        )
    if terminator == "&":
        return (
            "a trailing `&` backgrounds the process, so the run tool returns "
            "while it keeps running"
        )
    return None


def unbounded_launch_reason(command: str) -> str | None:
    """Return why *command* starts a process with no bound, else ``None``.

    Pure string analysis: no process is started, nothing touches disk.
    """
    text = _strip_quoted(str(command or ""))
    if not text.strip():
        return None
    for statement, terminator in _split_statements(text):
        cleaned = statement.strip()
        if not cleaned:
            continue
        reason = _statement_reason(cleaned, terminator)
        if reason:
            return reason
    return None


def listener_launch_refusal(command: str) -> str | None:
    """Return the model-facing refusal for an unbounded launch, else ``None``.

    This is the seam the ``run`` handler calls.  The wording tells the model
    how to do the same job in a bounded way instead of only saying "no".
    """
    reason = unbounded_launch_reason(command)
    if not reason:
        return None
    return _LISTENER_REFUSAL.format(command=command.strip(), why=reason)
