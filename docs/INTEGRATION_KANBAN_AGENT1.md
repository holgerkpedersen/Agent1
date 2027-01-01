# Integration of Kanban and Agent1 — How It Works

This document describes how the Kanban app and Agent1 exchange data **today**, based on
the current code (`harnessfix/kanban_bridge.py`, `harnessfix/issues.py`, `agent.py`),
not on the older design notes in `Integation of Kanban and Agent1.txt`.

Key point up front: the integration is a **message-queue bridge over two JSONL queue
directories** that live under `C:\Dev\Kanban\data\`. It is **not** a direct file sync of
`board-agent1.json`, and there is no automatic pipeline from `data\boards\agent1.json`
into Agent1. The board files are the Kanban app's own persistence; only *actions*
(create / update / move / delete cards) produce queue messages that Agent1 consumes.

---

## 1. System overview (topology)

```mermaid
flowchart LR
    subgraph KANBAN["Kanban app (C:\\Dev\\Kanban)"]
        UI["UI: frames & cards<br/>(Ideas / Issues / Planned / On-going / QA / Finished)"]
        B1[("board-agent1.json<br/>data/board-agent1.json — active board copy")]
        B2[("boards/agent1.json<br/>data/boards/agent1.json — catalog copy")]
        QK["queue-kanban-to-agent1/<br/>messages.jsonl + seq.txt"]
        QA_["queue-agent1-to-kanban/<br/>messages.jsonl + seq.txt"]
        MAP[(".card_id_map.json<br/>issue ↔ card ID map")]
        UI --- B1
        B1 -. "catalog copy at save" .-> B2
        UI -- "card CRUD emits message" --> QK
    end

    subgraph AGENT1["Agent1 (C:\\Dev\\Agent1)"]
        BOOT["agent.py main()<br/>_start_kanban_inbound()"]
        PROC["QueueProcessor daemon thread<br/>(polls every 5 s)"]
        ISSUES[("issue ledger<br/>.issues.json")]
        OUTQ["outbound enqueue<br/>issues._enqueue_sync(op, id, payload)"]
        BOOT --> PROC
        ISSUES -- "issue create/resolve emits" --> OUTQ
    end

    QK -- "Agent1 reads (inbound)" --> PROC
    PROC -- "apply card_create/update/move/delete<br/>+ link_ids" --> ISSUES
    OUTQ -- "append to queue-agent1-to-kanban" --> QA_
    QA_ -- "Kanban app drains (outbound)" --> UI
    PROC <-. "bidirectional ID mapping" .-> MAP
```

Notes:

- `active.json` in the Kanban data dir names the active board (`{"active": "agent1"}`);
  both sides read it, and per-board sync opt-in is stored in the board file's top-level
  `"sync"` map (e.g. `"sync": {"agent1": true}`).
- Both repos resolve `KANBAN_WORKING_DIR` to the **same physical directory** — that shared
  dir *is* the integration surface. Agent1's own `data\boards\` and legacy `queue-kanban-in/-out`
  directories are not used by the bridge.

## 2. Directory layout of the shared data root (`C:\Dev\Kanban\data`)

```mermaid
flowchart TD
    DATA["C:\\Dev\\Kanban\\data  (KANBAN_WORKING_DIR — single source of truth)"]
    DATA --> ACTIVE["active.json — which board is active, e.g. {\"active\": \"agent1\"}"]
    DATA --> BOARD["board-agent1.json — working copy of the Agent1 board<br/>(frames, cards, sync map)"]
    DATA --> BOARDS["boards/agent1.json — catalog copy written by the Kanban app"]
    DATA --> QIA["queue-kanban-to-agent1/<br/>messages.jsonl · seq.txt (writer counter) · offset.txt (reader cursor)"]
    DATA --> QAO["queue-agent1-to-kanban/<br/>messages.jsonl · seq.txt · offset.txt"]
    DATA --> IDMAP[".card_id_map.json — bidirectional issue↔card map<br/>(also .agent1_card_id_map.json exists as a legacy copy)"]
```

Queue file anatomy (one JSON object per line, append-only):

```json
{"op": "card_move", "source_id": "<card-guid>", "payload": {"frame_id": "<id>", "frame_title": "Issues"},
 "ts": "2026-10-09T22:33:39+00:00", "seq": 31, "retry_count": 0, "processed": false}
```

- `seq.txt` — the **writer's** sequence counter (must never be shared with the cursor).
- `offset.txt` — the **reader's** cursor; lines before it are considered consumed.
- A message that fails `MAX_RETRIES = 3` times is moved to `<queue>/dead_letters/`.

### Retry permission (`agent_core/retry_permission.py`)

Every inbound op declares an **effect class** in `_INBOUND_OP_EFFECT_CLASS`,
because the handler is what knows what the op does to the world. The class
decides whether a retry is permitted at all, and the decision is written onto
the retried line as `_retry_permission`:

| op | effect class | retry permitted when |
| --- | --- | --- |
| `card_create` | non_idempotent | the failed attempt proved it did NOT execute |
| `card_update`, `card_move`, `card_delete` | idempotent | always (re-applying converges) |
| `card_work` | keyed | the same key (`source_id`) is reused |

`proven_not_executed` is `True` only when the handler **returned False** — every
handler returns False from up-front validation, before any write. An exception
proves nothing and is not evidence. An op with no declared class gets no
permission: it logs `unknown_effect_class` and falls back to the bounded
`MAX_RETRIES` budget only. `INBOUND_RETRY_LEDGER` records each decision and
reports `settled_effect_violations` when one effect key was granted twice.

## 3. Kanban → Agent1: inbound flow (a card move)

```mermaid
sequenceDiagram
    autonumber
    participant U as User (Kanban UI)
    participant K as Kanban app
    participant Q as queue-kanban-to-agent1/<br/>messages.jsonl
    participant P as QueueProcessor<br/>(Agent1 daemon thread)
    participant B as kanban_bridge
    participant I as harnessfix/issues.py<br/>(.issues.json)

    U->>K: Drag card from "Planned" to "Issues" frame
    K->>Q: append {op:"card_move", source_id:<br/>card_guid, payload:{frame_title:"Issues"}, ts}
    Note over Q: seq advanced in seq.txt
    P->>Q: poll (every 5 s): read from offset.txt
    P->>B: process_inbound → _process_single_message(msg)
    B->>B: card_move → _lookup_issue_for(card_guid):<br/>resolve_id(.card_id_map.json) → issue id,<br/>else match locations "kanban:&lt;card_guid&gt;"<br/>(a hit writes the pair back into the map)
    B->>B: frame_title → FRAME_TO_STATUS → status<br/>(unknown column → None, no status opinion)
    alt the issue is in the ledger and the column is known
        B->>I: load_issues(); existing["status"] = status; save_issues()
        B-->>P: True (applied)
        P->>Q: advance offset.txt past the line
    else issue found but the column is not in FRAME_TO_STATUS
        B-->>P: True consumed — status left unchanged<br/>(an unknown column must not reset the issue)
    else card untracked — no map entry AND no kanban: location
        B-->>P: True consumed as a quiet no-op<br/>(permanent miss — retries can never help)
    else mapped but issue absent from ledger
        B-->>P: False → _record_failure: retry_count+1,<br/>re-append at tail; ≥3 fails → dead_letters/
    end
```

Frame title → issue status mapping (`FRAME_TO_STATUS` in `kanban_bridge.py`):

| Kanban frame (column title) | Agent1 issue status |
| --------------------------- | ------------------- |
| Issues                      | open                |
| Planned                     | planned             |
| On-going                    | in-progress         |
| Quality & Assurance         | reviewing           |
| Finished                    | resolved            |

## 4. Agent1 → Kanban: outbound flow

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent1 logic<br/>(issue collector, resolve, promote)
    participant S as issues._should_sync() gate
    participant E as kanban_bridge.enqueue
    participant Q as queue-agent1-to-kanban/<br/>messages.jsonl
    participant K as Kanban app

    A->>S: issue created / resolved / promoted
    S->>S: layer 1 — sync_enabled():<br/>env_flag_enabled("KANBAN_SYNC_ENABLED"):<br/>process env, then repo .env, truthy?
    S->>S: layer 2 — active_board_allows_agent1():<br/>active.json → board-<id>.json → "sync"."agent1" is truthy?
    alt both gates pass (fail-closed otherwise)
        S->>E: enqueue({op:"issue_create|issue_update|issue_resolve", source_id, payload})
        E->>Q: atomic append + fsync; seq = seq.txt+1
        K->>Q: Kanban drains the queue (creates/updates cards on its side)
    else any gate fails
        S-->>A: nothing enqueued — message NOT queued<br/>(board queues are held, not discarded)
    end
```

## 5. Two-layer sync gate (decision flow)

```mermaid
flowchart TD
    A["An issue changes in Agent1"] --> B{"process env KANBAN_SYNC_ENABLED set?"}
    B -- yes --> C1{"value truthy?<br/>(1/true/yes/on)"}
    B -- no --> C2{"repo .env KANBAN_SYNC_ENABLED truthy?<br/>(_read_env_file_value)"}
    C1 -- no --> OFF["SYNC OFF — enqueue nothing (fail closed)"]
    C2 -- no --> OFF
    C1 -- yes --> D["active_board_allows_agent1()"]
    C2 -- yes --> D
    D --> E{"active.json → active board id<br/>resolves to board-<id>.json?"}
    E -- "missing / malformed / path-like id" --> OFF
    E -- ok --> F{"board top-level \"sync\" map has<br/>\"agent1\": true ?"}
    F -- no/absent/falsy --> OFF
    F -- yes --> G["ENQUEUE message to queue-agent1-to-kanban"]
```

Both layers are read from disk on **every** call, so toggling the board in the Kanban UI
takes effect immediately without restarting Agent1.

## 6. ID mapping (`.card_id_map.json`) — how a card finds its issue

```mermaid
flowchart LR
    subgraph MAPFILE[".card_id_map.json (stored in the Kanban data root)"]
        direction TB
        M1["\"iss-general-kanban_f01a…\" ↔ \"f01a7cb8fb514e7d8e48f8d224b66d24\"<br/>(issue id ↔ card guid, stored BOTH directions)"]
    end
    subgraph WRITE["Written by"]
        W["_apply_card_create: make_issue(...)<br/>→ save → link_ids(issue_id, card_id)"]
    end
    subgraph READ["Read by"]
        R1["card_update / card_move / card_delete:<br/>_lookup_issue_for(card_guid):<br/>resolve_id(map) → issue id, else match<br/>issue locations 'kanban:&lt;card_guid&gt;'"]
    end
    WRITE --> MAPFILE --> READ
```

The mapping is bidirectional: `mapping[issue_id] = card_id` **and** `mapping[card_id] = issue_id`.
Every inbound handler resolves the card guid via `_lookup_issue_for`: the map entry first, then
the ledger's `kanban:<card_guid>` location (written by `_apply_card_create`), which also **heals**
the map by writing the pair back. The second step matters because the map is only a cache of the
link — in the live data it holds 357 keys, 280 of them card guids, and only 32 of those name a
card still on the board (248 are stale); a card whose issue
is in the ledger can be missing from it entirely. A card that was never *created through the
bridge* (added directly on the Kanban board) has neither a mapping entry nor a location: it is
**untracked**, so an update/move/delete for it can never resolve — a
*permanent* condition. Such messages are consumed as quiet no-ops (info log, message applied):
retrying a permanent miss three times only churns the queue toward dead-letter. A *mapped* lookup
whose issue is absent from the ledger stays a real anomaly: warning + failure → retry →
dead-letter. One-directional maps in earlier versions silently broke all follow-up updates of
bridged cards — bidirectional storage closed that; untracked-card noise (issue "Error when moving
a Kanban Card") closed the rest.

## 7. Message lifecycle (queue state machine per message)

```mermaid
stateDiagram-v2
    [*] --> Queued: enqueue() appends line<br/>seq = seq.txt+1, processed=false
    Queued --> Reading: reader passes offset.txt cursor
    Reading --> Applied: handler returns True<br/>(offset advances past it)
    Reading --> Malformed: JSON parse error
    Malformed --> Quarantined: moved to dead_letters/<br/>malformed_line_<i>.jsonl, offset advances
    Reading --> Retry1: handler raised / returned False<br/>retry_count=1, re-appended at tail
    Retry1 --> Retry2: fails again (retry_count=2)
    Retry2 --> DeadLettered: retry_count ≥ 3 →<br/>dead_letters/seq_<n>.jsonl (terminal)
    Applied --> [*]
    Quarantined --> [*]
    DeadLettered --> [*]
```

## 8. Board files vs queues — the mental model

```mermaid
flowchart LR
    subgraph STATE["State (the board JSON files)"]
        S1["board-agent1.json (working copy)<br/>boards/agent1.json (catalog copy)"]
    end
    subgraph EVENTS["Events (the queue JSONL files)"]
        E1["queue-kanban-to-agent1/messages.jsonl<br/>queue-agent1-to-kanban/messages.jsonl"]
    end
    S1 -- "UI action emits an event<br/>(card_create/update/move/delete)" --> E1
    E1 -- "Agent1 consumes events,<br/>updates .issues.json" --> ISSUES["Agent1 .issues.json"]
    style S1 fill:#e8f0fe
    style E1 fill:#fef7e0
```

The bridge is **event-sourced**: the board files are *state*, the queues carry *events*.
Nothing in Agent1 reads `board-agent1.json` or `boards/agent1.json` directly — they are
never "synced". A card move only reaches Agent1 if a `card_move` event line was appended
to `queue-kanban-to-agent1\messages.jsonl`.

## 9. Inbound handler reference (what each op does to `.issues.json`)

| op            | handler              | effect on issue                                                                                                                                                                                     | requires map hit?   |
| ------------- | -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| `card_create` | `_apply_card_create` | builds + **persists** a new issue (`make_issue` → upsert → save), then `link_ids(issue, card)`; tags `[category]`, `[severity:x]`, `[status:y]`; text split on `\n\n---\n` into evidence / approach | creates the mapping |
| `card_update` | `_apply_card_update` | updates title / appends `[note]` to evidence / replaces suggested_approach and status; saves ledger                                                                                                 | yes (via source_id) |
| `card_move`   | `_apply_card_move`   | sets issue `status` from `FRAME_TO_STATUS[frame_title]`; an unknown column supplies no status and leaves the record unchanged; stamps `resolved_at` on resolved/wontfix transitions | yes (via source_id) |
| `card_delete` | `_apply_card_delete` | resolves the issue with disposition `wontfix`, note "Card deleted from Kanban"                                                                                                                      | yes (via source_id) |
| `card_work`   | `_apply_card_work`   | claims the card (`claim_card_for_work`), sets status `in-progress`, reports it, then **runs the card** through `kanban_work_exec.execute_claimed_card` and appends the run's answer as `[work]` evidence | yes (via source_id) |

## 10. Boot wiring (who runs the reader)

```mermaid
flowchart TD
    A["agent.py main()"] --> B["_start_kanban_inbound()"]
    B --> C{"sync_enabled()? env → .env"}
    C -- "not '1'" --> Z["no processor — inbound queues stay unread"]
    C -- yes --> D{"_BOOT_HANDLES already has a processor?"}
    D -- yes --> E["reuse (idempotent per process)"]
    D -- no --> F["QueueProcessor(queue=QUEUE_KANBAN_TO_AGENT1, poll=5s)<br/>daemon thread 'kanban-inbound' + atexit stop()"]
```

Manual one-shot processing: `python -m harnessfix.kanban_bridge --process-in` (alias `--process`).

### 10a. Only ONE handler at a time — `handler.lock`

Inbound has a **single** entry point, `process_inbound()`, and it holds
`handling_lock()` for the whole drain. The lock is an OS file lock on
`<queue>\handler.lock` (the owner's pid/start time goes to
`handler.lock.owner.json`), so it is exclusive **across processes**, not just
across threads, and a crashed handler releases it instead of wedging the queue.

This matters because several processes legitimately want the same directory: the
agent's boot poller, a second REPL, the manual CLI, and the scheduled task below.
Before the lock, two of them read the same cursor, both applied the same lines,
and the slower one wrote its stale cursor back — the visible result being every
message applied 2–4 times with `retry_count` climbing, i.e. duplicated ids in
`messages.jsonl`.

A caller that cannot take the lock must treat it as *"somebody else is draining
this, leave it alone"* — never as an error to retry in a loop. `harnessfix.kanban_queue_repair`
refuses to rewrite the file under a live handler for the same reason.

### 10b. Scheduled drain — the queue empties with no agent session open

```mermaid
flowchart TD
    A["Task Scheduler<br/>\\Agent1\\Kanban Queue Drain (every 5 min)"] --> W["wscript.exe //B //Nologo<br/>scripts/run_hidden.vbs"]
    W -- "Run(cmd, 0, True)<br/>hidden window, waits" --> B["scripts/run_kanban_queue_drain.cmd"]
    B --> C["python -m harnessfix.kanban_bridge<br/>--process-in --timeout 120"]
    C --> D{"handler.lock free?"}
    D -- yes --> E["drain; advance offset.txt"]
    D -- "no (agent session polling)" --> F["wait up to 120 s, then exit 0<br/>the session owns the work"]
```

The poller in §10 only exists **inside** an interactive agent process. With no
session open the inbound queue is nobody's job, so messages accumulate and the
offset stops moving. The task fills exactly that gap:

| Piece | Value |
| --- | --- |
| Task name | `\Agent1\Kanban Queue Drain` |
| Action | `wscript.exe //B //Nologo "C:\Dev\Agent1\scripts\run_hidden.vbs"` |
| Hidden wrapper | `scripts\run_hidden.vbs` — runs the `.cmd` with window style `0` (SW_HIDE) |
| Real launcher | `C:\Dev\Agent1\scripts\run_kanban_queue_drain.cmd` (run by the wrapper) |
| Registered definition | `scripts\kanban_queue_drain_task.xml` (import with `schtasks /create /xml`) |
| Schedule | every 5 minutes, repeats indefinitely |
| Log | `reports\harnessfix\kanban_queue_drain.log` |
| Interpreter / cwd | absolute (`PYTHON_EXE`, `cd /d %REPO_ROOT%`) — a task gets a different PATH and no guaranteed "Start in", and trusting either fails with `0x80070002` |

It is a **one-shot drain, not a daemon**: an empty queue is a no-op that exits
immediately, so a frequent schedule costs nothing. It never starts a second
poller — it *is* the handler for its tick, and `--timeout` makes it wait for the
lock instead of reporting "Processed 0 messages" while a live session holds the
queue. Because of the lock in §10a it can run at any moment, including during an
active session, without applying a line twice.

#### Why the action is the VBS wrapper and not the `.cmd`

The task runs under `LogonType=InteractiveToken`, and Task Scheduler starts a
`.cmd` through `cmd.exe` **in the user's session**. So a console action puts a
`cmd.exe` window on the desktop every 5 minutes: it appears, steals focus from
whatever is being typed, and vanishes — 288 interruptions a day. Task Scheduler
has no "run hidden" flag for a console action, so the window has to be removed at
launch time: `scripts\run_hidden.vbs` calls `WScript.Shell.Run(cmd, 0, True)`,
and `intWindowStyle = 0` is `SW_HIDE` — the process is created with a hidden
window while keeping its console, so `chcp 65001`, `>>` logging and
`%ERRORLEVEL%` behave exactly as before.

Two alternatives were rejected, and the reasons are the ones that come back if
someone "simplifies" this later:

- **`pythonw.exe`** has no console at all, so the launcher's redirection,
  `chcp 65001` and `PYTHONIOENCODING` would be lost and the log would stop
  existing.
- **Running as `SYSTEM`** (session 0) also hides the window, but then the queue
  files, `offset.txt` and the log get SYSTEM ownership, which breaks the files
  the interactive agent must also write.

`bWaitOnReturn = True` matters as much as the window style: it makes the wrapper
wait and forward the drain's exit code via `WScript.Quit`. Without it the task's
"Last Run Result" is a meaningless `0` for every tick and a broken drain looks
healthy. `//B` is required too — a modal script-error box raised by a *hidden*
script would block the task forever with nothing on screen to explain it.

The registered definition is kept in the repo as
`scripts\kanban_queue_drain_task.xml` so the hidden action survives a
re-registration, and `tests/test_kanban_drain_launcher.py` asserts the action is
`wscript.exe` + `run_hidden.vbs` and **not** the `.cmd`.

Manage it with:

```bat
schtasks /query  /tn "\Agent1\Kanban Queue Drain" /fo LIST /v
schtasks /run    /tn "\Agent1\Kanban Queue Drain"
schtasks /change /tn "\Agent1\Kanban Queue Drain" /disable
schtasks /delete /tn "\Agent1\Kanban Queue Drain" /f
rem re-import the repo-tracked (hidden) definition:
schtasks /create /tn "\Agent1\Kanban Queue Drain" /xml scripts\kanban_queue_drain_task.xml /f
```

`tests/test_kanban_drain_launcher.py` pins the launcher to the real CLI (every
flag it passes is accepted by `main()`) and asserts the paths stay absolute, so a
renamed option cannot rot silently until a 03:00 failure. It also pins the hidden
wrapper (window style `0`, wait-and-propagate, absolute launcher path) and the
task action.

## 10c. Read-side tooling — the `kanban` REPL command and `kanban_inspect`

The bridge writes state; the read side answers "what does card X say, and where is
the link?" without hand-reading four files. Both live in Agent1 and are read-only
except the repair subcommands (`sync-descriptions`, `backfill-links`,
`repair-links`, `purge`),
which preview first and only write when explicitly told to, and `start`, which
writes one thing: the issue status that the board derives a column from.

| Command | Owner | What it gives you |
| --- | --- | --- |
| `kanban status` | `agent_core/commands/kanban_cmd.py` → `harnessfix/kanban_inspect.py:status_summary` | sync switches, active board, id-map health, queue depths, dead letters |
| `kanban card <key> [--full]` | same → `issue_view` + `composed_description` | resolves a **card id, issue id, card title or unique title prefix**; prints both sides, which hop found the link, column→status, the composed description, queued messages about that key |
| `kanban queue [--limit N]` | same → `queue_status` | unprocessed messages in **both** directions, each resolved to an issue id |
| `kanban board [board-id]` | same → `board_view` | frames with titles, the issue status each column maps to, and the cards |
| `kanban start <key> [--note "…"]` | same → `start_card_work` | the agent-initiated half of the card's double registration: resolves the key, applies the `in-progress` transition (`issue_store.start_work`) and persists the ledger, so the normal outbound `issue_update` moves the card to the column that status maps to (`ISSUE_TO_FRAME` → `On-going`). Status is the only half Agent1 writes — the frame is never written from this side. Refuses to reopen finished work, sends nothing when the status is already `in-progress`, and reports (writes nothing) when the key has no linked issue. Blocked in plan mode |
| `kanban keys` | same → `key_anatomy` | every key that travels between the repos and what it means |
| `kanban sync-descriptions [--dry-run]` | same → `sync_descriptions` | fills EMPTY issue fields from the card body (backfill for issues created before the bridge carried the body); never overwrites text; blocked in plan mode |
| `kanban purge [apply\|undo\|backups] [--board ID]` | same → `harnessfix/kanban_purge.py:plan_purge` / `apply_purge` / `restore_board` | deletes meaningless cards — exact placeholders (`x`, `bench`, `high`…) and pytest temp-path titles. **Read-only preview by default**; writes only on `apply`; `undo` restores the last backup and is itself undoable; `backups` lists them; blocked in plan mode |
| `kanban backfill-links [--dry-run] [--apply-closed] [--board ID]` | same → `backfill_card_links` | creates the missing issue for cards the bridge **never linked** (typed into the board JSON, restored from a backup, older than the sync). Those cards have no `kanban:<card>` location and no id-map entry, so every later message for them — update, move, delete, **work** — resolves to nothing and is consumed as a quiet no-op. Replays the bridge's own CREATE path per card, so the link lands in both places the bridge reads. Skips linked cards (re-runnable), fixture junk, and cards in a closed column unless `--apply-closed` (then they inherit the closed status instead of reopening). Blocked in plan mode |
| `kanban repair-links [--apply] [--only all\|dead\|broken] [--prune-locations]` | same → `repair_links` | the write side of `junk`: drops id-map links that can never resolve again. **Read-only preview by default**; `--apply` writes. A **broken** link with one live end keeps that end — the map entry is a cache, so a live issue survives (deleting it would orphan real work), and a live card reads as never-bridged so `backfill-links` can give it a fresh issue. A **dead** link is junk and its pair goes in **both** directions, since a half-dropped pair recreates the asymmetry one pass later. The ledger's `kanban:<card>` location is kept unless `--prune-locations`: it is the durable copy the map heals from, so a card that returns (purge undo, restored backup) re-links instead of being backfilled as a duplicate. Refuses to write when no live card or no live issue is visible, because on that reading every link looks dead. Blocked in plan mode only when `--apply`; a preview is always allowed |

The module runs standalone too (`python harnessfix/kanban_inspect.py card <id>`),
but **not** as `python -m harnessfix.kanban_inspect` — that form is refused by the
run sandbox's module allow-list, so use the REPL command.

The matching runbook is the vendored skill `skills/kanban-card-work/SKILL.md`: it
teaches the key anatomy, the "description did not move" diagnosis, and the loop
close-back. It is loaded when a request names a card (guarded by
`tests/test_vendored_skills.py`).

### Why a plain card description used to arrive empty

`card_to_issue_data` splits the card text into `evidence` / `suggested_approach`
**only** on the `\n\n---\n` separator or `[component:]`/`[note:]`/`[status:]` tags.
A plain paragraph has no tags, so both fields came out empty and the body was
dropped: kanban→agent1 moved a title with no content. `_apply_card_create` and
`_apply_card_update` now carry the raw description into the first EMPTY field
(create) and fill only empty fields, never overwriting existing text (update), and
never duplicating a body already present on the record. `kanban sync-descriptions`
repairs issues created before that fix.

### Why the Work button used to do nothing

`_apply_card_work` claimed the card, set the issue to `in-progress`, reported it
to the board and returned — its docstring said "Executing the issue is left to
the caller that checks the claim", but no such caller existed
(`harnessfix/issues.py:open_issues` had zero call sites outside tests). So the
Work button consumed the request, moved the card to `On-going`, and no Agent1
turn ever ran: the board said "in progress" while nothing progressed.

`harnessfix/kanban_work_exec.py` is that caller. After a claim is held,
`_apply_card_work` calls `execute_claimed_card(issue_id)`, which runs the
registered executor and appends the outcome to the issue as `[work]` evidence
(through `issues.update_issue`, so the outbound `issue_update` carries it to the
board). Two properties are deliberate:

- **Off unless opted in.** Execution needs `KANBAN_SYNC_ENABLED=1` **and**
  `KANBAN_CARD_WORK_EXECUTE=1`. Syncing bookkeeping and spending model time are
  different risks, so they are different switches; with the second unset the op
  stays the old claim-and-report and `run_card_work` returns `None`.
  Both are read through `kanban_bridge.env_flag_enabled`, so each resolves the
  same way — process env first, then the repo `.env` — and accepts the same
  spellings (`1`/`true`/`yes`/`on`; anything else is off). Reading
  `KANBAN_CARD_WORK_EXECUTE` from a bare `os.environ` made it a **dead switch**:
  nothing bridges `.env` into `os.environ`, so an operator who opted in exactly
  as documented still only got the claim-and-report.
- **Failures are values.** A raising or refusing executor becomes
  `{"ok": False, "error": …}` and is recorded, never re-raised — the message is
  already claimed, and a raise would be retried three times and dead-lettered.

The production executor `agent_turn_worker` runs exactly one turn on the live
REPL session's agent (`agent._shared_agent`, the same handle the dashboard uses)
with a prompt built from the card's own title, body and referenced files. With
no live session it fails closed with an explanation instead of doing nothing.

## 11. Historical defects this design fixed (why the code looks like this)

| Commit                | Defect it closed                                                                                                                                                                    |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `3ae4af9` feat(sync)  | Introduced the enqueue hook + bridge                                                                                                                                                |
| `4997765` fix(kanban) | Created issues were never persisted (phantom mappings); moves resolved by frame *id* (never matched, always fell back to "open"); malformed lines re-read forever — now quarantined |
| `15adbdc` fix(sync)   | Inbound poller was never wired into boot — all inbound messages sat unread; now `_start_kanban_inbound()` in `agent.py:main()`                                                      |
| `01e67b2` / `4054853` | `.env` master switch was dead (only env var counted); per-board opt-in added as a second layer, fail-closed                                                                         |

## 12. Operational checklist (why "the file is not updated")

If you move a card and see no effect on Agent1:

1. **Is the inbound queue being written?** Check `C:\Dev\Kanban\data\queue-kanban-to-agent1\messages.jsonl`
   — your move should be the last line, with `"op": "card_move"` and a fresh `ts`. If no new line exists,
   the Kanban app did not emit an event (e.g. the board's sync toggle is off, or you moved in a
   non-synced board).
2. **Is Agent1 running with sync enabled?** The reader only lives inside the agent process.
   `KANBAN_SYNC_ENABLED=1` must be set (env wins, repo `.env` fallback), then restart/start Agent1 —
   the poller runs every 5 s. One-shot: `python -m harnessfix.kanban_bridge --process-in`.
   A card that reaches `On-going` but never changes afterwards is the *other* switch: the claim
   happened, so sync worked, but `KANBAN_CARD_WORK_EXECUTE` was not enabled and the card was only
   claimed. Set it to `1` (process env wins, repo `.env` fallback — same resolver as
   `KANBAN_SYNC_ENABLED`) and restart Agent1. Check the issue's evidence for a `[work]` line — its
   absence means no turn ran.
3. **Is a sync-enabled board active?** `active.json` → `board-<id>.json` must have `"sync": {"agent1": true}`.
4. **Does the bridge know this card?** A card added directly on the board has neither a mapping
   entry nor an issue location; moves/updates of it are consumed as quiet no-ops (nothing to apply,
   no dead-letter). Check `.card_id_map.json` and the issue's `locations` for
   `kanban:<card_guid>` — a pair that exists only in the ledger is healed back into the map on the
   next message. A card that *is* mapped but whose issue has vanished from `.issues.json` is broken
   state: it warns, retries, and lands in `dead_letters/` after 3 tries.
5. **`boards\agent1.json` will never update from Agent1 automatically** — it is only written by the
   Kanban app when that board saves. Outbound replies land in `queue-agent1-to-kanban\messages.jsonl`;
   the Kanban app drains them into its own board state.

---

*Generated 2026-10-15 from: harnessfix/kanban_bridge.py (full read), harnessfix/issues.py (sync gate + enqueue hook), agent.py (_start_kanban_inbound, main), sync_kanban_to_agent1.py, live data under C:\Dev\Kanban\data (active.json, board-agent1.json with 7 frames / 95 cards, queue seq=12 offset=31, .card_id_map.json with 74 entries).*
