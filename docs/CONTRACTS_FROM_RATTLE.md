# Declared contracts, borrowed from Rattle

This note records what Agent1 took from the
[Rattle](https://github.com/rattle-dev/rattle) language (`C:\Dev\Rattle`) and
why that idea is stronger than what plain Python gives you.

## What Rattle does

A Rattle function states its obligations:

```rattle
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures  { specs.IsAt self.now index result.now }
{ .. }
```

Both clauses are **AnTT propositions**. They never run. The compiler lifts each
one into a proof obligation over the function's MIR, discharges the routine
ones from the borrow checker, and leaves the rest as a goal for a tactic or a
handwritten proof. So the rule holds for *every* input the program can be given,
including inputs no test ever tries, and it costs nothing at run time.

## What Agent1 has instead

`agent_core/contracts.py` brings the same *shape* of declaration to Python:

```python
@contract(ensures=Clause(_result_is_inside_root,
                         "the returned path is inside workspace_root",
                         name="contained"))
def normalize_path(workspace_root: Path, target_path: str) -> Path: ...
```

Applied to one live, security-relevant promise:
`security/path_utils.normalize_path` now declares the containment guarantee its
docstring had always made in prose.

Two more of Rattle's clause forms came across:

**Named clauses.** Rattle writes `ensures hit { .. }` and `ensures miss { .. }`
so a function with several promises can say which one it means. A `Clause` now
takes `name=`, and the violation message carries it:
`normalize_path: ensures clause violated -- contained: the returned path is
inside workspace_root`. `contract_text` renders it back as Rattle does,
`ensures contained { .. }`.

**The pre-call state.** Rattle's clauses reach the value from before the call
(`x.old`, `now.x`). An `ensures` clause may name `old` as a parameter and get a
mapping of the arguments as they were on entry, so "the list did not grow" or
"the count did not go down" is stated directly instead of being approximated
from the arguments the body has already mutated. The snapshot is a deep copy,
taken only when some clause actually names `old` — no wasted copy per call.

## Why it is smarter than plain Python

| | prose / tests | Python `assert` | Agent1 `@contract` | Rattle |
|---|---|---|---|---|
| rule is written down | yes | partially | yes | yes |
| rule is **checked** | only if a test remembers | yes | yes | yes |
| checked on inputs tests never try | no | no | no | **yes** |
| costs run time | no | yes | yes (switchable off) | **no** |
| can state obligations of the *caller* | no | no | `requires` | `requires` |
| a failing rule says *which* rule | only the message | no | clause `name` | `ensures NAME` |
| can compare before vs after the call | no | with a hand-kept copy | `old` | `x.old` |
| tools can introspect the rule | prose | no | `contracts_of` | compiler does |

Three gains that plain Python does not give:

1. **A rule that cannot drift from its text.** A `Clause` carries one predicate
   *and* the sentence describing it, so the sentence and the check cannot
   diverge the way a docstring and a test do.
2. **A rule that names its own violation.** A failure raises
   `ContractViolation` naming the function, whether it was `requires` or
   `ensures`, and the clause text — so a regression says which promise broke
   instead of producing an unrelated `AssertionError` deep in a call stack.
3. **A discoverable rule.** `contracts_of(func)` returns the declared clauses,
   so an audit or doc tool can list every promise a module makes, rather than
   scraping docstrings.

## Honest limits

Rattle **proves**; Agent1 **checks**. Rattle's guarantee ships with zero
run-time cost and holds for untested inputs, because the obligation is
discharged at compile time. Agent1's decorator checks a concrete call at run
time, so it catches only the case that actually ran — it is an audit harness,
not a proof, and it can be switched off with `AGENT_CONTRACTS=0` on a hot path.

So the useful places to spend it are narrow, security-relevant invariants that
are easy to regress (workspace containment, "never raises", "returns a sorted
list"), which is exactly where it was applied.
