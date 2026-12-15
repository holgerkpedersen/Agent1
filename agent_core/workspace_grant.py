"""Session-scoped permission to touch a workspace *outside* the working root.

Why this module exists (Kanban card 879f7d80 — ``AGENT_RUN_SANDBOX=strict``)
----------------------------------------------------------------------------
Strict mode gates the ``run`` tool on **binaries**: every shell segment must
start with an allow-listed name.  It never had a notion of *where* the command
acts, and two holes followed from that:

* ``python -m pytest C:\\Dev\\Kanban\\tests`` — an allow-listed binary pointed
  at another repository — ran unchallenged, so the sandbox governed the
  *program* but not the *workspace*.
* There was no legitimate way to do the same thing deliberately.  The prompt
  told the model "use an absolute path to touch anything outside the root",
  with nobody's consent behind it, and ``cd <other repo>`` is refused outright
  (``cd`` is not an allow-listed binary) with a message about binaries that
  never mentions the real problem: the working root.

The card asks for the missing half of the design: **strict mode must make the
workspace explicit, and the LLM must ask the user before the session may work
in another one.**  This module is the grant store behind that rule, plus the
command scan that finds the cross-workspace token in the first place.

The model cannot grant itself rights
------------------------------------
Grants are written only by the ``workspace grant`` REPL command
(:mod:`agent_core.commands.workspace_cmd`), which a human types.  No tool
exposes REPL commands, so nothing the model emits — including text it read
from a poisoned file or a web page — can widen its own scope.  Every refusal
built here carries the exact command the human has to run, so asking is a
one-liner and the decision stays human.

Stored shape
------------
``{"version": 1, "grants": [{"path": ..., "granted_at": ...}, ...]}`` in the
active session's state directory, so a grant dies with the session that made
it (the card says "for the current session").  The file is the source of
truth and is re-read on every check: a dashboard turn must see the same
grants, and a corrupt file fails closed to "no grants" rather than crashing a
turn.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any, Iterable

logger = logging.getLogger(__name__)

#: On-disk schema version.  An unknown version is treated as "no grants".
GRANT_VERSION = 1

#: Name of the grant file inside the session's state directory.
GRANT_FILENAME = "workspace_grants.json"

#: Marks the start of the grants line in the system prompt (single source:
#: ``agent_core.run_utils`` owns the marker list used by the block stripper).
GRANTS_PROMPT_PREFIX = "Workspace access granted this session:"

#: Directories never descended into — kept for callers that later walk trees.
_PRUNE_DIRS = frozenset(
    {
        "node_modules",
        "__pycache__",
        ".git",
        ".venv",
        "venv",
        "build",
        "dist",
        "site-packages",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
    }
)

#: Environment variables naming system roots the agent legitimately reads
#: (a compiler path, ``SYSTEMROOT``, a venv).  Never a project checkout.
_SYSTEM_ENV_ROOTS = (
    "SYSTEMROOT",
    "WINDIR",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramData",
    "APPDATA",
    "LOCALAPPDATA",
)


# ── path helpers ────────────────────────────────────────────────────────────


def canonical(path: str) -> str:
    """Return the comparison form of *path* (absolute, real, case-folded).

    Case folding is what makes ``C:\\Dev\\Kanban`` and ``c:\\dev\\kanban`` the
    same workspace on Windows; ``realpath`` is what stops a symlink or a
    ``..`` from claiming containment it does not have.

    It is a *comparison form for spelling a path*, not an answer to "is this
    the same directory": ``normcase`` is a no-op on POSIX, so it cannot know
    that a mount folds case.  Decisions that must be right ask the filesystem
    through :func:`same_directory` instead.
    """
    try:
        expanded = os.path.expanduser(str(path or "").strip().strip("'\""))
        if not expanded:
            return ""
        return os.path.normcase(os.path.realpath(os.path.abspath(expanded)))
    except (OSError, ValueError):
        return ""


def same_directory(a: str, b: str) -> bool:
    """True when *a* and *b* name the same directory on disk.

    Asked of the filesystem (``os.path.samefile`` -> device + inode / file
    index) rather than of the path strings, because ``os.path.normcase`` is a
    documented no-op on POSIX and therefore says nothing about whether the
    mount folds case: macOS HFS+/APFS do, Linux does not.  So ``/Volumes/x/Run``
    and ``/Volumes/x/run`` (or a bind mount, or a link spelled another way)
    are one directory that the string form called two.

    Falls back to the comparison form when either path does not exist, which
    is the case ``is_under`` needs for a grant target that was typed but not
    yet created.
    """
    left, right = canonical(a), canonical(b)
    if not left or not right:
        return False
    if left == right:
        return True
    try:
        return os.path.samefile(str(a).strip("'\"") if a else "", str(b).strip("'\""))
    except (OSError, ValueError):
        # Not an error: an absent path (or a file where a directory was
        # expected) simply cannot be identified, so the string answer stands.
        return False


def is_under(path: str, root: str) -> bool:
    """True when *path* is *root* or lives inside it.

    Two questions, in this order.  First, is it the SAME directory — decided by
    file identity (``same_directory``), so a mount whose case folding differs
    from ``os.path.normcase``'s guess, a bind mount or an alias cannot make one
    directory look like a different one.  Then, is it strictly inside — prefix
    matching on the canonical forms with an explicit separator, so
    ``C:\\Dev\\Agent1`` never "contains" ``C:\\Dev\\Agent1x``: the classic
    sandbox bypass a naive ``startswith`` lets through.
    """
    candidate = canonical(path)
    boundary = canonical(root)
    if not candidate or not boundary:
        return False
    if same_directory(path, root):
        return True
    return candidate.startswith(boundary.rstrip("\\/") + os.sep)


def within_any(path: str, roots: Iterable[str]) -> bool:
    """True when *path* is inside (or equal to) at least one of *roots*.

    Used for grants: a grant on ``C:\\Dev\\Kanban`` covers what is inside it
    and nothing else.  An *ancestor* of a grant is deliberately NOT covered —
    granting one repository must never hand out the whole ``C:\\Dev`` tree.
    """
    return any(is_under(path, root) for root in roots if root)


def covered_by_any(path: str, roots: Iterable[str]) -> bool:
    """True when *path* is inside *roots* **or** is one of their ancestors.

    The ancestor direction is what keeps ordinary commands quiet: a listing of
    ``C:\\Dev`` (the parent of the working root) is not a workspace switch, so
    it must not be refused.  The descendant direction is the containment
    check.  Unrelated paths are never covered.
    """
    candidate = canonical(path)
    if not candidate:
        return False
    boundary_dir = candidate.rstrip("\\/") + os.sep
    for root in roots:
        if not root:
            continue
        boundary = canonical(root)
        if not boundary:
            continue
        if same_directory(path, root) or candidate.startswith(
            boundary.rstrip("\\/") + os.sep
        ):
            return True
        if boundary.startswith(boundary_dir):
            return True
    return False


def default_exempt_paths(state_dir: str | None = None) -> list[str]:
    """System locations a command may name without a workspace grant.

    Only *system* roots belong here (a temp directory, the interpreter, the
    OS install, the agent's own session state): a project checkout must never
    be exempt, or the grant would have a hole big enough to drive a repo
    through.  Every entry is optional — a missing one simply drops out.
    """
    candidates: list[str] = []
    try:
        candidates.append(tempfile.gettempdir())
    except (OSError, ValueError):  # pragma: no cover - exotic environments
        pass
    for env_name in _SYSTEM_ENV_ROOTS:
        value = os.environ.get(env_name)
        if value:
            candidates.append(value)
    for attr in ("prefix", "base_prefix", "exec_prefix"):
        value = getattr(sys, attr, "")
        if value:
            candidates.append(str(value))
    if state_dir:
        candidates.append(state_dir)
    return [path for path in candidates if path and os.path.isdir(path)]


# ── grant store ─────────────────────────────────────────────────────────────


def grant_file_for(agent: Any) -> str:
    """Path of the session's grant file (``""`` when unknowable).

    Grants live in the ACTIVE SESSION's state directory, so they die with the
    session that made them (the card asks for "the current session" only) and a
    dashboard turn sees the same file as the REPL.  Shared by the REPL command
    and the run-tool check so both always agree on the location.
    """
    state_dir = ""
    try:
        from agent_core.session import context as session_context

        state_dir = str(session_context.current_paths().state_dir or "")
    except Exception:  # pragma: no cover - session layer absent in some tests
        logger.debug("Session paths unavailable for grants", exc_info=True)
        state_dir = str(getattr(agent, "_session_state_dir", "") or "")
    if not state_dir:
        return ""
    return os.path.join(state_dir, GRANT_FILENAME)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_grants(grant_file: str | None) -> list[dict[str, Any]]:
    """Return the stored grants, or an empty list (never raises).

    Fail-closed: a missing, unreadable, corrupt or future-version file yields
    no grants, so a damaged store can only ever *refuse* more, never grant.
    """
    if not grant_file or not os.path.isfile(grant_file):
        return []
    try:
        with open(grant_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        logger.warning("Workspace grant file unreadable: %s", grant_file, exc_info=True)
        return []
    if not isinstance(payload, dict):
        return []
    if payload.get("version") != GRANT_VERSION:
        logger.warning(
            "Workspace grant file has version %r (expected %r); ignoring it",
            payload.get("version"),
            GRANT_VERSION,
        )
        return []
    grants = payload.get("grants")
    if not isinstance(grants, list):
        return []
    return [item for item in grants if isinstance(item, dict) and item.get("path")]


def granted_paths(grant_file: str | None) -> list[str]:
    """Return the granted root paths, in the order they were granted."""
    return [str(item["path"]) for item in load_grants(grant_file)]


def _save_grants(grant_file: str, grants: list[dict[str, Any]]) -> None:
    """Write *grants* atomically (a ``.tmp`` sibling then ``os.replace``)."""
    payload = {"version": GRANT_VERSION, "grants": grants}
    parent = os.path.dirname(os.path.abspath(grant_file))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = grant_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, grant_file)


def add_grant(grant_file: str, path: str) -> str:
    """Grant *path* for the session and return its absolute form.

    Granting the same root twice is a no-op, so the file keeps one entry per
    workspace instead of growing on every repeated ``workspace grant``.
    """
    target = os.path.abspath(os.path.expanduser(str(path or "").strip().strip("'\"")))
    if not os.path.isdir(target):
        raise ValueError(f"not a directory: {target}")
    grants = load_grants(grant_file)
    if any(canonical(str(g["path"])) == canonical(target) for g in grants):
        return target
    grants.append({"path": target, "granted_at": _now_iso()})
    _save_grants(grant_file, grants)
    logger.warning("Workspace access granted for this session: %s", target)
    return target


def remove_grant(grant_file: str, path: str) -> bool:
    """Drop the grant for *path*; return True when one was removed."""
    target = canonical(path)
    grants = load_grants(grant_file)
    kept = [g for g in grants if canonical(str(g["path"])) != target]
    if len(kept) == len(grants):
        return False
    _save_grants(grant_file, kept)
    logger.warning("Workspace access revoked for this session: %s", path)
    return True


def clear_grants(grant_file: str) -> int:
    """Remove every grant; return how many were dropped."""
    grants = load_grants(grant_file)
    if grants:
        _save_grants(grant_file, [])
        logger.warning("All workspace grants cleared (%d)", len(grants))
    return len(grants)


def is_granted(path: str, grant_file: str | None) -> bool:
    """True when *path* is inside a workspace granted for this session."""
    return within_any(path, granted_paths(grant_file))


# ── command scanning ────────────────────────────────────────────────────────


class WorkspaceScopeViolation:
    """One command token that reaches outside the allowed roots."""

    __slots__ = ("token", "resolved")

    def __init__(self, token: str, resolved: str) -> None:
        self.token = token
        self.resolved = resolved

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"WorkspaceScopeViolation({self.token!r} -> {self.resolved!r})"


def _is_windows_switch(token: str) -> bool:
    """True for an ``cmd.exe``/``findstr`` style SWITCH such as ``/n`` or ``/c:x``.

    A command may arrive with ``/``-prefixed SWITCHES: ``findstr /n x file.txt``
    and ``... | findstr /c:"passed"`` are ordinary commands, and on Windows
    ``os.path.isabs`` reports their switches as absolute locations (it resolves
    them to ``C:\\n`` / ``C:\\c:"passed"``).  Treating those as paths refused the
    command as a cross-workspace reach, so the run tool rejected ``findstr``
    (CI: ``test_permissive_fallback_keeps_non_allowlisted_commands_running``
    and the piped ``--lf | findstr`` case in the elapsed-budget test).

    The check is deliberately host-independent: the same command text reaches
    this scanner on a POSIX runner, where the token is a genuine absolute path
    and would be refused there instead.  So the decision is made by SHAPE, not
    by ``os.name``:

    * a single leading ``/``, a short (1-2 char) alphanumeric flag, and no
      separator anywhere in the token — ``/n``, ``/c``, ``/q``, ``/c:x``;
    * leading drive-relative spelling in a command context — ``/c:"passed"``.

    Everything else stays a path: ``/usr/bin/python``, ``/etc/passwd``,
    ``//host/share`` (UNC), ``/dev/null`` and any token with a further
    separator, so real POSIX locations are still scanned and refused.
    """
    if not token.startswith("/") or token.startswith(("//", "\\\\")):
        return False
    body = token[1:]
    if not body or any(sep in body for sep in ("/", "\\")):
        return False
    # ``/c:"passed"`` — a drive-relative spelling, or a ``flag:value`` switch.
    head, colon, _rest = body.partition(":")
    if colon and head.isalnum() and len(head) <= 2:
        return True
    # ``/n``, ``/q``: a one- or two-character switch.  A real POSIX root is
    # never that short (``/tmp``, ``/usr``, ``/etc`` are longer), so nothing a
    # command could legitimately point into is swallowed here.
    return body.isalnum() and len(body) <= 2


def _looks_like_path(token: str) -> bool:
    """True when *token* can plausibly name a filesystem location.

    Absolute forms (``C:\\x``, ``/usr/x``, ``\\\\host\\share``, ``~/x``) and
    ``..``-relative forms count.  A bare word never does, so ordinary
    arguments and flags cost nothing to scan — and neither does a Windows
    command switch (:func:`_is_windows_switch`).
    """
    if not token or len(token) < 2:
        return False
    if token.startswith(("../", "..\\", "~/", "//", "\\\\")):
        return True
    if _is_windows_switch(token):
        return False
    return os.path.isabs(token)


#: A quoted span (kept whole, spaces and separators included) or a bare
#: whitespace-delimited word.  Quoting matters: a path with a space
#: (``"C:\\Dev\\My Repo\\tests"``) is ONE location, and splitting it would
#: invent ``C:\\Dev\\My`` — an absolute path outside every root, i.e. a false
#: refusal of a perfectly legitimate command.
_TOKEN_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|(\S+)')

#: Leading shell operators glued to a token (``>C:\\x``, ``|C:\\x``).
_OPERATOR_PREFIXES = (">>", ">", "|", "&&", "||")


def _walk_path_tokens(raw: str) -> Iterable[str]:
    """Yield the path-like tokens of *raw*, respecting quotes.

    Deliberately a tokenizer, not a shell parser: the run tool owns parsing,
    and this check only needs to spot a filesystem location anywhere in the
    command (``--root C:\\x``, ``-C C:\\x``, ``C:\\x`` after ``;``).
    """
    for match in _TOKEN_RE.finditer(raw.replace("\t", " ")):
        quoted, single, bare = match.group(1), match.group(2), match.group(3)
        candidate = quoted if quoted is not None else single
        if candidate is None:
            candidate = bare or ""
            for prefix in _OPERATOR_PREFIXES:
                if candidate.startswith(prefix):
                    candidate = candidate[len(prefix) :]
                    break
        candidate = candidate.strip().rstrip(";,")
        if _looks_like_path(candidate):
            yield candidate


def _resolve_token(token: str, base_dir: str) -> str:
    """Absolute, canonical form of *token* (relative tokens use *base_dir*).

    A command may reach this scanner with Windows separators even on a POSIX
    host — a fixture that builds ``f"{repo}\\tests"`` or a documented
    ``dir\\file`` command does exactly that.  ``os.path`` has no idea that
    ``\\`` is a separator on Linux, so the token kept its backslashes and
    canonicalised to ``/tmp/x/kanban\\tests``: a path INSIDE the allowed root
    then read as an escape (CI: ``test_scan_allows_a_granted_workspace`` and
    ``test_scan_catches_a_relative_escape``).  Normalising to the host
    separator first makes containment host-independent.
    """
    text = token if os.sep == "\\" else token.replace("\\", "/")
    expanded = os.path.expanduser(text)
    if not os.path.isabs(expanded):
        expanded = os.path.join(base_dir or os.getcwd(), expanded)
    return canonical(expanded)


def find_scope_violation(
    command: str,
    allowed_roots: Iterable[str],
    base_dir: str = "",
    exempt_paths: Iterable[str] = (),
) -> WorkspaceScopeViolation | None:
    """Return the first path token of *command* that escapes *allowed_roots*.

    One rule, in this order: a path token is a violation when it is **not**
    inside an allowed root (or one of their ancestors), **and** it is not
    inside an exempt system location.  Relative tokens are resolved against
    *base_dir* (the working root the command runs in) so ``..\\Kanban\\tests``
    is caught as well as the absolute form.

    Ancestors of an allowed root are allowed because a listing of ``C:\\Dev``
    is not a workspace switch; the *grant* check then runs on the token's
    resolved path, where an ancestor is NOT covered.  An exempt location is
    matched with STRICT containment (``within_any``): ``C:\\Users\\x\\Temp``
    covers itself and its children, never ``C:\\Users``.
    """
    roots = [str(root) for root in allowed_roots if root]
    if not roots:
        return None
    exempt = [path for path in exempt_paths if path]
    for token in _walk_path_tokens(command):
        resolved = _resolve_token(token, base_dir)
        if not resolved:
            continue
        if covered_by_any(resolved, roots):
            continue
        if exempt and within_any(resolved, exempt):
            continue
        return WorkspaceScopeViolation(token, resolved)
    return None


# ── refusal text ────────────────────────────────────────────────────────────


def grant_command(path: str) -> str:
    """The REPL command the human runs to allow *path* for this session."""
    return f'workspace grant "{os.path.abspath(path)}"'


def refusal_message(
    violation: WorkspaceScopeViolation,
    root: str,
    grant_file: str | None,
) -> str:
    """Explain the cross-workspace refusal and name the human's next step.

    The message has three jobs: say WHAT was refused, say WHY (strict mode
    keeps the workspace explicit), and give the exact command the human types.
    It never offers the model a way to approve itself.
    """
    granted = granted_paths(grant_file)
    lines = [
        "Error: workspace access not granted (strict sandbox mode).",
        f"The command reaches outside the working root: {root}",
        f"  refused token: {violation.token}",
    ]
    if granted:
        lines.append("Granted this session: " + ", ".join(granted))
    lines.append(
        "Cross-workspace work needs the user's approval for THIS session. "
        "ASK the user; they run:"
    )
    lines.append(f"  {grant_command(violation.resolved)}")
    lines.append(
        'Then repeat the command — or switch the whole session with '
        '`workspace <path>`, or reset it with `workspace reset`.'
    )
    return "\n".join(lines)


def summary_lines(grant_file: str | None, limit: int = 6) -> list[str]:
    """Prompt-block lines describing the grants in force (empty when none)."""
    grants = granted_paths(grant_file)
    if not grants:
        return []
    shown = grants[:limit]
    extra = len(grants) - len(shown)
    text = ", ".join(shown)
    if extra > 0:
        text += f" (+{extra} more; `workspace grants` lists them)"
    return [f"{GRANTS_PROMPT_PREFIX} {text}"]
