"""Which workspace am I working on? Alias registry and canonical comparison.

:mod:`agent_core.workspace` answers *where is the root* (a path).  It says
nothing about **whose** root it is, so the human and the model both have to
recognise the checkout by looking at the path.  That is how a prompt that says
"the Kanban board" gets edits aimed at Agent1's checkout: the alias in the
sentence is never tied to a physical directory anywhere in the runtime.

This module supplies exactly that missing link, and nothing else:

* :func:`alias_table` — the ``name -> absolute root`` map, merged from
  built-in defaults, ``AGENT_WORKSPACE_ALIASES``, and the per-user file
  (``~/.agent/workspaces.json``, override with ``AGENT_WORKSPACE_ALIAS_FILE``).
* :func:`workspace_name` — the inverse lookup for the root in force, so the
  prompt can label the workspace instead of only printing a path.
* :func:`mentioned_workspaces` — the workspaces a message names, which is what
  turns "Kanban" in a sentence into ``C:\\Dev\\Kanban``.
* :func:`mention_advice` — the one-line guard telling the model that the run
  is sitting in a *different* checkout than the one being discussed.

Precedence deliberately mirrors :func:`agent_core.workspace.resolve_workspace`:
built-ins are defaults, the environment overrides them, and the user file wins
over both, so a machine-specific mapping is never frozen into the source.

Two safety rules make this module safe to call from a prompt builder:

* **Never raises.**  A corrupt alias file is ignored (logged) and lookup
  returns ``""`` rather than breaking a chat turn — the same fail-open contract
  ``agent_core.habits.load_habits`` follows.
* **Never resolves the workspace.**  Nothing here decides where files are
  written; it only *describes* a root.  A wrong entry can therefore produce a
  misleading label, never a misplaced write.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

#: Environment variable holding ``name=path`` pairs, separated by ``;`` or ``,``.
WORKSPACE_ALIAS_ENV = "AGENT_WORKSPACE_ALIASES"

#: Environment variable overriding the per-user alias file location.
ALIAS_FILE_ENV = "AGENT_WORKSPACE_ALIAS_FILE"

#: Default aliases for the checkouts this project is normally pointed at, as
#: ``(names, path)`` groups.  Every name in a group is a synonym for the same
#: checkout, and an override of *any* name in the group moves *all* of them —
#: otherwise overriding ``agent1`` would leave ``agent`` pointing at the stale
#: built-in path, and a message saying "Agent" would warn about a workspace the
#: user had already remapped.
#:
#: They are *defaults*: the environment and the user file override them, and a
#: mention only counts when the directory actually exists (see
#: :func:`mentioned_workspaces`), so an entry for a path this machine lacks is
#: inert instead of misleading.
BUILTIN_ALIAS_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("agent1", "agent"), r"C:\Dev\Agent1"),
    (("kanban",), r"C:\Dev\Kanban"),
    (("strata",), r"C:\Dev\Strata"),
)

#: Flattened ``alias -> path`` view of :data:`BUILTIN_ALIAS_GROUPS`.
BUILTIN_ALIASES: dict[str, str] = {
    name: path for names, path in BUILTIN_ALIAS_GROUPS for name in names
}

#: ``alias -> the group it belongs to``, so an override can fan out.
_GROUP_OF: dict[str, tuple[str, ...]] = {
    name: names for names, _ in BUILTIN_ALIAS_GROUPS for name in names
}

#: Splits the ``AGENT_WORKSPACE_ALIASES`` value into pairs.
_PAIR_SPLIT = re.compile(r"[;,]+")

#: A word that may name a workspace: letters/digits/._- only.
_TOKEN_RE = re.compile(r"[A-Za-z0-9._-]+")


class WorkspaceIdentityError(ValueError):
    """Raised for a malformed alias name or path supplied by a caller."""


def _abs(raw: str | os.PathLike[str]) -> str:
    """Expand and absolutise *raw* (``~`` and Windows separators included)."""
    text = os.path.expanduser(str(raw).strip())
    try:
        from agent_core.path_utils import to_windows_path

        text = to_windows_path(text)
    except Exception:  # pragma: no cover - pure convenience helper
        logger.debug("to_windows_path unavailable", exc_info=True)
    return os.path.abspath(text)


def canonical(path: str | os.PathLike[str] | None) -> str:
    """Return the comparable form of *path*, or ``""`` when it is unusable.

    ``realpath`` resolves symlinks and a Windows 8.3 short name to its long
    form, and ``normcase`` folds case and separators, so the paths printed by
    ``git``, ``dir`` and the shell all compare equal.

    The case fold is applied on EVERY host, not just Windows: ``normcase`` is
    a no-op on POSIX, so ``C:\\Dev\\Kanban`` folded but ``/tmp/KANBAN`` did
    not, and naming the workspace in a different case found nothing
    (CI: ``test_workspace_name_ignores_trailing_separator_and_case``).  This
    is a *comparison* form, never a path used for I/O, and the module's
    contract is that a wrong match can mislabel a root but never move a write.
    """
    if not path:
        return ""
    try:
        folded = os.path.normcase(os.path.realpath(os.path.abspath(str(path))))
    except (TypeError, ValueError, OSError):
        return ""
    return folded.lower()


def normalize_alias(name: str | None) -> str:
    """Fold an alias to its lookup key (case-insensitive, separator-free)."""
    text = str(name or "").strip().lower()
    if not text:
        return ""
    return text.replace("\\", "-").replace("/", "-").strip("-")


def alias_file_path() -> Path:
    """The per-user alias file (``~/.agent/workspaces.json`` by default)."""
    override = os.environ.get(ALIAS_FILE_ENV, "").strip()
    if override:
        return Path(os.path.expanduser(override))
    return Path(os.path.expanduser("~")) / ".agent" / "workspaces.json"


def _parse_env_aliases(raw: str) -> dict[str, str]:
    """Parse ``name=path;name=path`` into a mapping, skipping bad pairs."""
    pairs: dict[str, str] = {}
    for chunk in _PAIR_SPLIT.split(raw or ""):
        item = chunk.strip()
        if not item:
            continue
        name, sep, path = item.partition("=")
        key = normalize_alias(name)
        if not sep or not key or not path.strip():
            logger.warning("Ignoring malformed %s entry %r", WORKSPACE_ALIAS_ENV, item)
            continue
        pairs[key] = path.strip()
    return pairs


def load_user_aliases(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Read the per-user alias file; returns ``{}`` when missing or corrupt.

    Never raises: a broken file must not stop a chat turn, so it is logged and
    treated as absent (the caller keeps the built-in and environment entries).
    """
    target = Path(os.path.expanduser(str(path))) if path else alias_file_path()
    try:
        if not target.is_file():
            return {}
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Workspace alias file %s unreadable; ignoring it.", target)
        return {}
    if isinstance(data, dict):
        # Accept both {"aliases": {...}} and a flat {"kanban": "..."} file.
        section = data.get("aliases")
        data = section if isinstance(section, dict) else data
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for name, value in data.items():
        key = normalize_alias(str(name))
        if key and isinstance(value, (str, os.PathLike)) and str(value).strip():
            out[key] = str(value).strip()
    return out


def _expand(names: str, overrides: dict[str, str]) -> list[str]:
    """Every name that must follow *names* when it is overridden.

    An alias that belongs to a built-in group drags its synonyms along, so
    remapping ``agent1`` also remaps ``agent``.  A name outside any group
    stands alone.
    """
    return list(_GROUP_OF.get(normalize_alias(names), (normalize_alias(names),)))


def alias_table(
    *,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> dict[str, str]:
    """Merge built-ins, ``AGENT_WORKSPACE_ALIASES`` and the user file to paths.

    Returns ``alias -> absolute path``.  Later sources win, which is why the
    user file is applied last.  Overriding one name of a built-in group
    (:data:`BUILTIN_ALIAS_GROUPS`) moves the whole group, so ``agent1`` and
    ``agent`` can never disagree about which checkout they name.  *env* and
    *user_aliases* let tests pin the inputs without touching the environment.
    """
    environ = os.environ if env is None else env
    merged: dict[str, str] = {k: _abs(v) for k, v in BUILTIN_ALIASES.items()}

    def apply(pairs: dict[str, str]) -> None:
        for raw_name, raw_path in pairs.items():
            key = normalize_alias(str(raw_name))
            text = str(raw_path).strip()
            if not key or not text:
                continue
            target = _abs(text)
            for name in _expand(key, merged):
                merged[name] = target

    apply(_parse_env_aliases(environ.get(WORKSPACE_ALIAS_ENV, "")))
    apply(load_user_aliases() if user_aliases is None else user_aliases)
    return merged


def register_alias(name: str, path: str | os.PathLike[str]) -> str:
    """Persist *name* -> *path* in the user file and return the stored path.

    Raises :class:`WorkspaceIdentityError` for an empty name, a non-directory
    *path*, or an unwritable file — this is an explicit user action, so a
    failure must be visible instead of silently ignored.
    """
    key = normalize_alias(name)
    if not key:
        raise WorkspaceIdentityError("An alias needs a name (letters or digits).")
    resolved = _abs(path)
    if not os.path.isdir(resolved):
        raise WorkspaceIdentityError(f"Not a directory: {resolved}")
    target = alias_file_path()
    current = load_user_aliases(target)
    current[key] = resolved
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(
            json.dumps({"aliases": current}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
    except OSError as exc:
        raise WorkspaceIdentityError(f"Cannot write {target}: {exc}") from exc
    return resolved


def unregister_alias(name: str) -> bool:
    """Remove *name* from the user file; ``True`` when an entry went away."""
    key = normalize_alias(name)
    target = alias_file_path()
    current = load_user_aliases(target)
    if key not in current:
        return False
    del current[key]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"aliases": current}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover - defensive
        raise WorkspaceIdentityError(f"Cannot write {target}: {exc}") from exc
    return True


def primary_alias(name: str) -> bool:
    """True when *name* is the first (canonical) name of its built-in group."""
    key = normalize_alias(name)
    group = _GROUP_OF.get(key)
    return bool(group) and group[0] == key


def workspace_name(
    path: str | os.PathLike[str] | None,
    *,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> str:
    """The alias naming *path*, or ``""`` when no alias points at it.

    The comparison is canonical, so the same directory reached through a
    symlink, a trailing separator or different letter case still matches.

    Several aliases can name one directory (``agent`` / ``agent1``).  The
    group's canonical name wins over its synonyms, and the remaining ties fall
    back to alphabetical order, so the label is stable instead of depending on
    dict order.
    """
    want = canonical(path)
    if not want:
        return ""
    table = alias_table(env=env, user_aliases=user_aliases)
    matches = sorted(
        name for name, candidate in table.items() if canonical(candidate) == want
    )
    if not matches:
        return ""
    primaries = [name for name in matches if primary_alias(name)]
    return (primaries or matches)[0]


def resolve_alias(
    name: str,
    *,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> str:
    """Return the absolute root for *name*, or ``""`` when unknown."""
    table = alias_table(env=env, user_aliases=user_aliases)
    return table.get(normalize_alias(name), "")


@dataclass(frozen=True)
class WorkspaceIdentity:
    """A workspace described by path plus the alias that names it."""

    path: str
    name: str

    @property
    def label(self) -> str:
        """How to refer to this workspace in prose."""
        return self.name or os.path.basename(self.path.rstrip("\\/")) or self.path


def describe_identity(
    path: str | os.PathLike[str] | None,
    *,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> WorkspaceIdentity:
    """Describe *path*, attaching its alias when one is registered."""
    resolved = _abs(path) if path else ""
    name = (
        workspace_name(resolved, env=env, user_aliases=user_aliases)
        if resolved
        else ""
    )
    return WorkspaceIdentity(path=resolved, name=name)


def _tokens(text: str) -> list[str]:
    """Lower-cased word tokens of *text*, longest first for multi-word names."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def mentioned_workspaces(
    text: str,
    *,
    current: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> list[WorkspaceIdentity]:
    """The workspaces *text* names, as identities, excluding the current one.

    Only aliases that point at an existing directory are considered, so a
    built-in entry for a checkout this machine does not have can never drive a
    warning.  Whole-word matching keeps "Agent1" from being found inside
    "Agent10" and, because the current root's own alias is dropped, a message
    that merely mentions the repo the run is already in stays silent.
    """
    current_canon = canonical(current)
    tokens = set(_tokens(text))
    if not tokens:
        return []
    found: list[WorkspaceIdentity] = []
    seen: set[str] = set()
    for name, path in sorted(alias_table(env=env, user_aliases=user_aliases).items()):
        if name not in tokens:
            continue
        key = canonical(path)
        if not key or key in seen or key == current_canon:
            continue
        if not os.path.isdir(path):
            continue
        seen.add(key)
        found.append(WorkspaceIdentity(path=path, name=name))
    return found


def mention_advice(
    text: str,
    current: str | os.PathLike[str] | None = None,
    *,
    env: dict[str, str] | None = None,
    user_aliases: dict[str, str] | None = None,
) -> str:
    """One-line guard when *text* talks about a workspace other than *current*.

    Returns ``""`` for the ordinary case (no mention, or a mention of the root
    in force), so a prompt for the current repo gains no line at all.
    """
    others = mentioned_workspaces(
        text, current=current, env=env, user_aliases=user_aliases
    )
    if not others:
        return ""
    here = describe_identity(current, env=env, user_aliases=user_aliases)
    named = ", ".join(f"{o.name} ({o.path})" for o in others)
    return (
        f"This request mentions {named}, but the run is working in "
        f"{here.label} ({here.path}). Switch with `workspace <path>` only if "
        "the task really targets that repository; otherwise ignore the name."
    )


__all__ = [
    "ALIAS_FILE_ENV",
    "BUILTIN_ALIASES",
    "BUILTIN_ALIAS_GROUPS",
    "WORKSPACE_ALIAS_ENV",
    "WorkspaceIdentity",
    "WorkspaceIdentityError",
    "alias_file_path",
    "alias_table",
    "canonical",
    "describe_identity",
    "load_user_aliases",
    "mention_advice",
    "mentioned_workspaces",
    "normalize_alias",
    "primary_alias",
    "register_alias",
    "resolve_alias",
    "unregister_alias",
    "workspace_name",
]
