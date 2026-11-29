"""Workspace command — show or switch the directory the agent works on.

``workspace`` shows the root in force, ``workspace <path>`` switches it and
``workspace reset`` returns to the resolved default.

``workspace alias`` is the *name* half of the same question: it shows, sets and
removes the ``name -> root`` entries from
:mod:`agent_core.workspace_identity`.  Without it the alias table is read-only
for the user (it could only be edited by hand-editing
``~/.agent/workspaces.json`` or setting ``AGENT_WORKSPACE_ALIASES``), so the
prompt block that ties "the Kanban board" to ``C:\\Dev\\Kanban`` had no way to
be taught a new name.

The switch only sets ``agent._nlp_workspace``: every NLP tool already resolves
its working directory through :func:`agent_core.handlers.nlp_tools.
_effective_ws_dir`, which prefers that override, so no tool needs to know this
command exists.  After the switch the system prompt is rebuilt so the model
sees the new root on the very next turn instead of inferring it from tool
results — that inference is what produced edits and test runs aimed at the
wrong repository.
"""

from __future__ import annotations

import logging
import os

from .base import Command

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Agent

logger = logging.getLogger(__name__)


def _current_root(agent: "Agent") -> str:
    """The root in force, or ``""`` when there is no agent to ask.

    A command always arrives with an agent from the REPL, but the alias branch
    only needs the root for its display, so an absent agent must degrade to an
    unmarked listing instead of raising.
    """
    if agent is None:
        return ""
    try:
        from agent_core.handlers.nlp_tools import _effective_ws_dir

        return _effective_ws_dir(agent)
    except Exception:
        logger.debug("Effective workspace unavailable", exc_info=True)
        return ""


def _rebuild_prompt(agent: "Agent") -> None:
    """Re-render the system prompt after an alias change (never raises).

    The identity block is rendered from the alias table, so a save without a
    rebuild would keep advertising the previous table for the whole session.
    """
    refresh = getattr(agent, "_refresh_system_message", None)
    if not callable(refresh):
        return
    try:
        refresh()
    except Exception:
        logger.debug("System prompt rebuild skipped", exc_info=True)


class WorkspaceCommand(Command):
    """Show or switch the agent's working root."""

    @property
    def name(self) -> str:
        return "workspace"

    @property
    def help_text(self) -> str:
        return (
            "workspace [path|reset|alias|grant] - Show or switch the working root\n"
            "  workspace        show the effective root and its git branch\n"
            "  workspace <path> work in <path> from the next tool call on\n"
            "  workspace reset  return to the default root\n"
            "  workspace grant <path>   allow <path> for THIS session (strict)\n"
            "  workspace grants         list the workspaces granted this session\n"
            "  workspace revoke <path>  withdraw a grant\n"
            "  workspace alias                list name -> root aliases\n"
            "  workspace alias <name> <path>  name a root (saved for later runs)\n"
            "  workspace alias rm <name>      forget one alias\n"
            "  An alias turns a name in a request into a real directory.\n"
            "  A grant is what the model ASKS FOR when it needs another repo:\n"
            "  strict mode refuses cross-workspace commands until you grant it.\n"
            "  The model is told the root, its alias and the grants in force."
        )

    def _report(self, agent: "Agent", note: str = "") -> None:
        """Print the root now in force (plus *note* when given)."""
        from agent_core.handlers.nlp_tools import _effective_ws_dir
        from agent_core.prompts.context_blocks import _git_branch_label
        from agent_core.workspace_identity import workspace_name

        effective = _effective_ws_dir(agent)
        print(f"Workspace: {effective}")
        name = workspace_name(effective)
        if name:
            print(f"  alias: {name}")
        branch = _git_branch_label(effective)
        if branch:
            print(f"  git branch: {branch}")
        else:
            print("  not a git working tree")
        if note:
            print(f"  {note}")

    async def execute(self, args: list[str], agent: "Agent") -> bool:
        requested = " ".join(args).strip().strip('"').strip("'")
        head = requested.lower().split(" ", 1)[0]
        if head == "alias":
            rest = requested.split()[1:]
            return self._alias(agent, rest)
        if head in ("grant", "allow"):
            return self._grant(agent, requested.split()[1:])
        if head in ("grants", "granted"):
            return self._list_grants(agent)
        if head in ("revoke", "ungrant"):
            return self._revoke(agent, requested.split()[1:])
        if not requested or requested.lower() in ("show", "status"):
            self._report(agent, f"started from {os.getcwd()}")
            return True

        if requested.lower() == "reset":
            agent._nlp_workspace = None
            agent._refresh_system_message()
            getattr(agent, "_snapshot_session_meta", lambda: None)()
            self._report(agent, "reset to the default root.")
            return True

        path = os.path.abspath(os.path.expanduser(requested))
        if not os.path.isdir(path):
            self.error(f"not a directory: {path} (workspace unchanged)")
            return False

        agent._nlp_workspace = path
        # Rebuild now: the WORKSPACE block is read from the prompt history on
        # the next turn, so a stale block would keep advertising the old root.
        agent._refresh_system_message()
        getattr(agent, "_snapshot_session_meta", lambda: None)()
        self._report(agent, "switched.")
        return True

    # ── grant subcommands (strict-mode cross-workspace access) ─────────

    def _grant(self, agent: "Agent", rest: list[str]) -> bool:
        """Grant a workspace for this session.

        This is the human half of strict mode's workspace rule: the model is
        refused any command that reaches outside the working root and is told
        to ASK, and the user answers by typing this.  Nothing the model emits
        can call it — no tool exposes REPL commands — so scope only ever widens
        by a human decision.
        """
        from agent_core import workspace_grant as wg

        target = " ".join(rest).strip().strip('"').strip("'")
        if not target:
            self.error("usage: workspace grant <path>")
            return True
        grant_file = wg.grant_file_for(agent)
        if not grant_file:
            self.error("no session state directory — grants unavailable")
            return False
        try:
            stored = wg.add_grant(grant_file, target)
        except (ValueError, OSError) as exc:
            self.error(f"{exc} (workspace access unchanged)")
            return False
        self.success(f"  granted for this session: {stored}")
        print(f"  stored in: {grant_file}")
        _rebuild_prompt(agent)
        return True

    def _list_grants(self, agent: "Agent") -> bool:
        from agent_core import workspace_grant as wg

        grant_file = wg.grant_file_for(agent)
        if not grant_file:
            self.error("no session state directory — grants unavailable")
            return True
        grants = wg.load_grants(grant_file)
        if not grants:
            print("No workspace grants for this session.")
            print("  grant one with: workspace grant <path>")
            return True
        print("Workspace access granted for this session:")
        for item in grants:
            print(f"  {item.get('path')}  (granted {item.get('granted_at', '?')})")
        print(f"  stored in: {grant_file}")
        return True

    def _revoke(self, agent: "Agent", rest: list[str]) -> bool:
        from agent_core import workspace_grant as wg

        target = " ".join(rest).strip().strip('"').strip("'")
        if not target:
            self.error("usage: workspace revoke <path>")
            return True
        grant_file = wg.grant_file_for(agent)
        if not grant_file:
            self.error("no session state directory — grants unavailable")
            return False
        if wg.remove_grant(grant_file, target):
            self.success(f"  revoked: {target}")
        else:
            self.error(f"no grant for {target} in this session")
        _rebuild_prompt(agent)
        return True

    # ── alias subcommand ───────────────────────────────────────────────

    def _alias(self, agent: "Agent", rest: list[str]) -> bool:
        """List, set or remove a ``name -> root`` alias.

        The alias table is what turns a name in a request into a directory, so
        this is the one place the user can teach the agent a new one.  Writes
        go through :func:`agent_core.workspace_identity.register_alias`, which
        validates the directory before saving, so a typo cannot be stored.
        """
        from agent_core import workspace_identity as wi

        if not rest or rest[0].lower() in ("show", "list"):
            self._list_aliases(agent)
            return True

        if rest[0].lower() in ("rm", "remove", "delete"):
            if len(rest) < 2:
                self.error("usage: workspace alias rm <name>")
                return True
            name = rest[1]
            try:
                removed = wi.unregister_alias(name)
            except wi.WorkspaceIdentityError as exc:
                self.error(str(exc))
                return False
            if removed:
                self.success(f"  forgot alias {wi.normalize_alias(name)}")
            else:
                self.error(
                    f"no alias {wi.normalize_alias(name)} in {wi.alias_file_path()}"
                )
            _rebuild_prompt(agent)
            return True

        if len(rest) < 2:
            self.error("usage: workspace alias <name> <path>")
            return True

        name = rest[0]
        # A quoted path with spaces comes through as several args, so the rest
        # of the line is the path — the same rule the switch branch follows.
        target = " ".join(rest[1:]).strip().strip('"').strip("'")
        try:
            stored = wi.register_alias(name, os.path.expanduser(target))
        except wi.WorkspaceIdentityError as exc:
            self.error(str(exc))
            return False
        self.success(f"  {wi.normalize_alias(name)} -> {stored}")
        # The identity block is rendered from the table, so rebuild the prompt
        # or the model keeps the old alias list for the rest of the session.
        _rebuild_prompt(agent)
        return True

    def _list_aliases(self, agent: "Agent") -> None:
        """Print the merged alias table, marking the root in force."""
        from agent_core.workspace_identity import (
            alias_file_path,
            alias_table,
            canonical,
            workspace_name,
        )

        root = _current_root(agent)
        current = canonical(root)
        print(f"Aliases (built-in < env < {alias_file_path()}):")
        for name, path in sorted(alias_table().items()):
            marker = " << current" if canonical(path) == current else ""
            state = "" if os.path.isdir(path) else "  [missing]"
            print(f"  {name} -> {path}{state}{marker}")
        if root and not workspace_name(root):
            print("  (the current root has no alias; add one with:")
            print(f'   workspace alias <name> "{root}")')

