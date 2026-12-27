# Research — Five Measured Improvements from the Runtime Corpus

Scope: find the five highest-value improvements the workspace's own
artifacts point at. Every number below was measured from this repository
with a script during this session; no number is estimated. Where a claim
turned out to be weaker than first thought, that is stated.

Sources of evidence (all local, all read-only):

| Artifact | Size | Used for |
|---|---|---|
| `reports/traces/*.jsonl` | 5,253 trace files | guard counts, interrupted runs, iteration counts |
| `.metrics_events.jsonl` | 1,543 `turn/quality` events | quality distribution |
| `.decisions.json` | 571 decisions | audit meta-warnings |
| `agent_core/llm/tool_loop.py` | 162 KB, 3,430 lines | compaction code |

## Finding 1 — in-loop compaction is thrashing (highest value)

Measured across 5,253 traces:

- `in_loop_compact` guard events: **52,998**.
- Every other guard combined: `path_miss` 1,312, `stuck` 1,093,
  `deadline` 161, `budget_exhausted` 122, `abandonment_resume` 16,
  `no_mutation` 13, `intent_mismatch` 5, `steering` 4.
- **372 traces** fire compaction 50 or more times; the worst traces fire it
  **150** times in a single run.
- Traces that compact average **51.1** `step_start` iterations; traces that
  never compact average **8.1**.

Cause, from the code: the trigger and the target are the same bound.

- Trigger: `agent_core/llm/tool_loop.py:1526` —
  `if self.in_loop_compact and (len(current_messages) > self.compact_max_messages or _total_chars(current_messages) > effective_budget)`.
- Target: `_compact_messages` (`agent_core/llm/tool_loop.py:616`) compacts
  *down to* `max_messages` / `char_budget`, with
  `compact_max_messages` defaulting to `_IN_LOOP_MAX_MESSAGES = 80`
  (`agent_core/llm/tool_loop.py:439`).

So one tool exchange after a compaction puts the list back over the bound
and the guard fires again on the next iteration.

Suggested fix: compact to a low-water mark (for example half of
`compact_max_messages` and half of the char budget) so the next iteration
cannot re-trigger, and emit the `in_loop_compact` event once per compaction
of a run rather than once per iteration.

## Finding 2 — the interrupted-run metric undercounts

- Raw scan: **541** traces have no `loop_end` event.
- `scripts/audit_invariants.py` reports **167** interrupted.
- The filter is `not graph.has_loop_end() and len(graph.steps) >= 3`
  (`scripts/audit_invariants.py:113`).
- Reconciled: 135 of the 541 have 3 or more `step_start` events; the other
  **406 have fewer than 3**, so they are invisible to the audit.

The 406 short ones are not noise: 303 of the 541 stop at `task_begin`, 123
at `step_start`, 83 at `tool_call`, 29 at `guard_triggered`.

Suggested fix: count a trace as interrupted regardless of step count (or
report the two counts separately), so a run that dies before its third step
is not silently excluded from the ratio.

## Finding 3 — the `stuck` guard carries almost all wrap-up pressure

Guard distribution (see Finding 1 for raw counts): `stuck` fires 1,093
times against `deadline` 161 and `budget_exhausted` 122. `no_mutation` fires
only 13 times, so wrap-up pressure arrives through `stuck` rather than
through the dedicated no-progress guard. Worth a tuning pass on the `stuck`
thresholds and on whether its note repeats per iteration (same emit pattern
as Finding 1).

## Finding 4 — quality is bimodal, not a gradient

`turn/quality` over 1,543 events: mean **0.741**, with **172 events scoring
exactly 0.0** and no event scoring between 0.0 and 0.6. A gap that wide
means 0.0 marks a distinct failure mode (aborted turn, empty response,
failed call), not a slightly worse answer.

Suggested fix: attach the reason to a zero-quality turn so the 172 can be
triaged without replaying the traces.

One outlier worth recording: a single `command.elapsed.seconds` metric of
**28,839 s** (about 8 hours).

## Finding 5 — large files and audit bookkeeping

Files well past the 100 KB refactor threshold:

| File | Size | Lines |
|---|---|---|
| `agent_core/commands/implement_cmd.py` | 209 KB | 4,663 |
| `agent_core/commands/fix_cmd.py` | 164 KB | 4,010 |
| `agent_core/llm/tool_loop.py` | 162 KB | 3,430 |
| `agent_core/commands/optimize_cmd.py` | 117 KB | 2,788 |

`agent_core/llm/tool_loop.py` is the one to split first, because Findings 1
and 3 both live in it.

Audit bookkeeping — closed with `decide revalidate --apply`: 10 of the 11
stored `meta_warnings` on 9 decisions (#080, #082, #083, #084, #086, #087,
#088, #105, #106) had already cleared and were dropped. The one survivor is
`#084: Affected file does not exist in workspace: .plans.json`, which is a
true positive: the repository keeps `.docs/<run>/.plans.jsonl`, there is no
`.plans.json`.

Correction to an earlier working note: `build/` is already listed in
`.gitignore`, so `build/lib/...` copies are a local build artifact, not
uncommitted repository content. Search hits from that directory are still
misleading, but this is a local environment detail, not a repo defect.

## Verification

- `python scripts/audit_invariants.py` ends `OK (warnings are
  informational).`
- The three tests that were failing at the start of this session pass:
  `tests/test_steering.py::test_dashboard_post_steering_without_chat_is_a_clean_error`,
  `tests/test_subprocess_utils_characterization.py::TestRunSubprocessWithTimeout::test_shell_builtin_with_dangerous_args_rejected`,
  `tests/test_text_policy.py::TestAuditScriptWiring::test_real_repo_is_emoji_free`.

## Implementation status (end of session)

Shipped in this working tree:

- **Finding 1 — compaction low-water mark.** `agent_core/llm/tool_loop.py`:
  the in-loop compaction now aims at HALF the trigger bound
  (`compact_target_messages`, `compact_target_chars`), with a fallback to
  the trigger bound when a single oversized newest result leaves nothing to
  drop, so one exchange can no longer re-cross the trigger immediately.
- **Finding 2 — interrupted-run metric.** `scripts/audit_invariants.py`:
  a trace without `loop_end` counts as interrupted from step 1
  (`len(graph.steps) > 0` instead of `>= 3`) and the report also names how
  many of them stopped before step 3.
- **Finding 3 — repeated `GUARD_STUCK` notes.** `agent_core/llm/tool_loop.py`:
  `_last_guard_note` suppresses an identical consecutive stuck note (both
  the duplicate-call and same-result `run` emit sites); the terminal
  dup-call break keeps emitting once.

Verified: `python -m pytest tests/test_tool_loop_nlp.py` — 113 passed.

- **Finding 4 — triage reason on a zero-quality turn.**
  `agent_core/run_utils.py` sets the triage tag (`last_quality_reason`) from
  the same inputs as the score, and `agent_core/turn_loop.py` stamps it onto
  the `turn/quality` metrics event only when the score is 0.0
  (`llm_error` / `zero_quality`), leaving non-zero events unchanged.
- **Finding 5 — split `tool_loop.py`.** Two seams moved out, and
  `agent_core/llm/tool_loop.py` re-exports every name so the historical
  import surface is unchanged. Compaction: `agent_core/llm/in_loop_compaction.py`
  (pure functions on message lists). Display: `agent_core/llm/tool_loop_display.py`
  (the NORMAL/INTENT printers, summaries and phrasing helpers) plus
  `agent_core/llm/tool_result_kind.py` (`is_tool_error_result`, kept in its
  own module so the display layer can classify an error without importing the
  loop). `tool_loop.py` went from 162.4 KB / 3,430 lines on disk to 110.8 KB /
  2,220 and remains a section 4 target above the 100 KB limit.
- **Finding 5 (bookkeeping) — `meta_warnings` clearing.**
  `agent_core/decisions.py` adds `revalidate_meta_warnings(ws, apply=...)`,
  surfaced as `decide revalidate [--apply]`: it re-checks each stored
  warning against the workspace as it is now and, with `--apply`, drops only
  the warnings that cleared.

Additional regression coverage added: `tests/test_audit_trace_health.py`
(interrupted-run metric from step 1, plus the "stopped before step 3"
count) and `tests/test_loop_compaction.py::TestCompactionLowWaterMark`
(each compaction leaves headroom below the trigger bound).
