# Kanban integration notes (archived from the knowledge graph)

These facts used to live as `facts/kanban-*` entries in `agent_memory.json`.
Each was far wider than the 200-char prompt entry cap
(`MAX_KG_ENTRY_CHARS`), so the prompt could not carry them: they were dropped
whole while the stored graph overflowed the 6000-char / 40-line block caps and
pushed *other* entries out of the model's view.

They are archived here in full so the knowledge is not lost. The graph now
keeps a one-line pointer to this file. Read this file when you work on the
Kanban drain or a card does not behave.

## Incremental status

Two of these are **dated audit snapshots** (2026-11-29) and may no longer
describe the board. Re-audit before acting on their numbers.

## `kanban-drain-task` — the scheduled drain

Scheduled task `\Agent1\Kanban Queue Drain` (every 5 min) runs
`wscript.exe //B //Nologo scripts/run_hidden.vbs` ->
`scripts/run_kanban_queue_drain.cmd` ->
`python -m harnessfix.kanban_bridge --process-in --timeout 120`.

`run_hidden.vbs` uses `WScript.Shell.Run(cmd, 0, True)`: window style 0 = no
`cmd.exe` popup, `bWaitOnReturn` propagates the real exit code (verified:
missing launcher -> 9009).

LIVE REGISTRATION HAD DRIFTED to the `.cmd` directly (the popup cause); fixed
2026-11-29 with:

```
schtasks /create /tn "\Agent1\Kanban Queue Drain" /xml scripts/kanban_queue_drain_task.xml /f
```

Verify drift: `schtasks /query /v /fo LIST | findstr "Task To Run"` must show
`wscript.exe`.

Task registers NO work executor, so a Work press drained there is
claimed+logged but never executed — execution needs a live agent session.

## `kanban-card-work-flag` — the work executor flag

`KANBAN_CARD_WORK_EXECUTE=1` is set in `C:\Dev\Agent1\.env` (resolved from the
`.env` file when the process env is unset; `env_flag_enabled`).

Verified: `sync_enabled` True, `install_default_executor_if_enabled` True ->
executor `agent_turn_worker`. Card moves need only the drain; card EXECUTION
needs a running Agent1 REPL.

## `kanban-board-json-shape` — the board file schema

`Kanban/data/board-<board>.json` is
`{frames:[{id,title,card_ids,is_reserved}], cards:{...}, sync:{}}`.

Cards live in the top-level `cards` dict; frames only hold `card_ids`. Reading
`fr["cards"]` yields 0 and looks like an empty board — use `b["cards"]`.

## `kanban-queue-hygiene-20261129` — audit snapshot 2026-11-29

Queues empty both ways; junk cards 0; dead letters 10 inbound + 6 outbound, all
historical (`retry_count` 3) — live ones resolve to issues already
resolved/done.

Map links: an earlier note here said "41 dead map links". That count was wrong
— `junk_audit` judged card liveness against the **active** board only, while
`.card_id_map.json` is shared by the whole catalog. Re-audited with all boards
counted, the 41 split into two very different piles:

* **12 dead links (6 card↔issue pairs)** — both ends gone (deleted issues from
  `iss-best-effort-except-*` / `iss-dup-*` / `iss-cat-*` fixtures). Safe junk.
* **44 broken links** — one end still alive (mostly a live `iss-general-kanban_*`
  or `iss-e2e-test-*` whose card is gone). Deleting these would orphan real
  issues; they want a repair, not a purge.

No supported prune tool exists for either pile. 10 unlinked board cards are ALL
in Finished, so `backfill-links` skips them by design (`--apply-closed` only).
No action taken.
