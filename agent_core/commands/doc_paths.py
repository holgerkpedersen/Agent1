"""Timestamped document folders for workflow-generated markdown files.

Workflow pipeline docs (spec / analysis / plan / entities / tasks) used to be
written to the workspace root (``project_*.md``), polluting the repo.  They
now live in ``.docs/<YYYY-MM-DD_HH-MM-SS>/`` — one folder per run, so
repeated runs stay apart.  ``.docs/`` is git-ignored (see .gitignore).

Readers (implement / fix / decide) use :func:`find_doc` to locate the newest
copy: latest run folder first, workspace root second (legacy files).
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

DOCS_DIR_NAME = ".docs"

#: Run folder names are ``YYYY-MM-DD_HH-MM-SS`` (plus an optional ``_N``
#: suffix from same-second collisions in :func:`new_run_dir`).  Anything else
#: under .docs/ — e.g. a stray ``__pycache__`` — is NOT a run folder, and
#: lexicographic max() would otherwise pick it as the "latest" run.
_RUN_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(_\d+)?$")

#: Document names produced by the workflow pipeline (used by readers).
WORKFLOW_DOC_NAMES = (
    "project_spec.md",
    "project_features.md",
    "project_analysis.md",
    "project_plan.md",
    "project_entities.md",
    "project_tasks.md",
)


def strip_quotes(value: str) -> str:
    """Remove ONE pair of matching surrounding quotes from a REPL token.

    The REPL splits a typed line with ``shlex.split(user_input, posix=False)``,
    which KEEPS the quotes, so ``plan "C:\\a\\analysis.md" "C:\\a\\plan.txt"``
    arrives with literal quote characters.  Joined into a path they make
    ``open()`` fail with ``OSError: [Errno 22] Invalid argument`` (Windows).
    Tokens without surrounding quotes are returned unchanged.
    """
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def run_stamp(now: datetime | None = None) -> str:
    """Timestamp folder name ``YYYY-MM-DD_HH-MM-SS`` (lexicographically sortable)."""
    return (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")


def docs_root(workspace: str | Path) -> Path:
    """The ``.docs`` directory under *workspace* (created if missing)."""
    root = Path(workspace) / DOCS_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def new_run_dir(workspace: str | Path, now: datetime | None = None) -> Path:
    """Create and return a fresh ``.docs/<stamp>/`` run folder.

    If two runs start in the same second the folder gets a ``_2``, ``_3`` ...
    suffix so runs never share a folder.
    """
    stamp = run_stamp(now)
    run = docs_root(workspace) / stamp
    n = 1
    while run.exists():
        n += 1
        run = docs_root(workspace) / f"{stamp}_{n}"
    run.mkdir(parents=True, exist_ok=True)
    return run


def latest_run_dir(workspace: str | Path) -> Path | None:
    """Most recent ``.docs/<stamp>/`` folder, or ``None`` when there are none.

    Folder names are timestamps, so lexicographic order is chronological.
    """
    root = Path(workspace) / DOCS_DIR_NAME
    if not root.is_dir():
        return None
    # Only timestamp-named folders are run folders — a stray directory such
    # as __pycache__ sorts after every real stamp and would otherwise win.
    runs = [d for d in root.iterdir() if d.is_dir() and _RUN_DIR_RE.match(d.name)]
    if not runs:
        return None
    return max(runs, key=lambda d: d.name)


def find_doc(workspace: str | Path, name: str) -> str | None:
    """Locate *name*: newest run folder first, then the workspace root (legacy).

    Returns a path string, or ``None`` when the doc exists in neither place.
    """
    run = latest_run_dir(workspace)
    if run is not None:
        cand = run / name
        if cand.is_file():
            return str(cand)
    legacy = Path(workspace) / name
    if legacy.is_file():
        return str(legacy)
    return None


def find_input(workspace: str | Path, path: str) -> str:
    """Resolve an input argument.

    *path* is interpreted against the WORKSPACE: relative inputs are joined
    with *workspace* FIRST (never the process CWD), then checked; the newest
    ``.docs`` run folder (or root) copy of its basename is used as fallback.
    Always returns an absolute path; when nothing is found, the resolved
    absolute path is returned so the caller's own "file not found" error
    still fires.

    Surrounding quotes are stripped first: the REPL tokenizes with
    ``shlex.split(..., posix=False)``, which keeps the quotes, so a pasted
    ``"C:\\Users\\me\\dir\\analysis.md"`` arrives quoted and would otherwise
    be joined into a path containing quote characters (``OSError: [Errno 22]
    Invalid argument`` on Windows).
    """
    path = strip_quotes(path)
    ws = str(Path(workspace).resolve())
    abs_path = path if os.path.isabs(path) else os.path.join(ws, path)
    if os.path.exists(abs_path):
        return abs_path
    found = find_doc(ws, os.path.basename(abs_path))
    return found if found else abs_path


def same_file(a: str | Path, b: str | Path) -> bool:
    """True when *a* and *b* name the same file on disk (case/sep-insensitive).

    Existing paths are compared by *identity* (device + inode / file index),
    which is what catches a case-only difference on a case-INSENSITIVE POSIX
    filesystem: macOS HFS+/APFS fold case, yet ``os.path.normcase`` is a no-op
    there and ``realpath`` does not case-fold either, so a string comparison
    reported ``/Users/me/Plan.txt`` and ``/users/me/plan.txt`` as different
    files — and ``output_conflict`` would have let the pipeline overwrite its
    own input.  Identity also sees through a hardlink, which a text comparison
    never could.

    A non-existent path (or one the OS refuses to stat) falls back to its
    normalised absolute form, so ``C:\\x\\plan.txt`` and ``c:/x/./plan.txt``
    still match before the file exists — the contract ``output_conflict``
    relies on when it checks a not-yet-written output.
    """
    if not a or not b:
        return False
    try:
        return os.path.samefile(str(a), str(b))
    except (OSError, ValueError):
        pass
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(
        os.path.realpath(str(b))
    )


def output_conflict(
    out_path: str | Path,
    inputs: list[str | Path] | tuple[str | Path, ...],
    *,
    force: bool = False,
) -> str | None:
    """Reason why *out_path* must NOT be written, or ``None`` when it is safe.

    Two rules, in order:

    1. **Never clobber an input.** The generated document consumes *inputs*
       (analysis, plan); writing the output onto one of them destroys the
       source mid-pipeline.  Not overridable by ``force`` — it is always a
       mistake, e.g. ``plan <analysis.md> <plan.txt>`` would have replaced the
       human-written spec with generated markdown.
    2. **Do not silently replace an existing file** unless *force* is given.

    Callers print the returned reason; keeping the decision here means
    ``plan``, ``entities`` and ``taskplan`` cannot drift apart.
    """
    for src in inputs:
        if src and same_file(out_path, src):
            return f"output would overwrite input file: {src}"
    if not force and os.path.exists(str(out_path)):
        return f"output file already exists: {out_path}"
    return None


def resolve_output(
    workspace: str | Path, out_arg: str, sibling_of: str | None = None
) -> str:
    """Resolve a command output argument.

    - Explicit paths (relative with a directory, or absolute) are respected
      as given.
    - Bare filenames (no directory component) are routed into a run folder:
      the folder containing *sibling_of* when it lives in one (so a manual
      plan/entities/taskplan pipeline stays in a single run folder), else a
      fresh ``.docs/<stamp>/`` folder.

    Surrounding quotes (kept by the REPL's ``shlex.split(..., posix=False)``)
    are stripped first, so a bare ``"plan.txt"`` still counts as a bare name
    and an explicit ``"C:\\dir\\plan.txt"`` is not written into a quoted path.
    """
    out_arg = strip_quotes(out_arg)
    if os.path.isabs(out_arg) or os.path.dirname(out_arg):
        return out_arg
    if sibling_of:
        parent = Path(sibling_of).parent
        if parent.is_dir() and parent.parent.name == DOCS_DIR_NAME:
            return str(parent / out_arg)
    return str(new_run_dir(workspace) / out_arg)
