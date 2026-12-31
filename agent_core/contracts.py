"""Declared function contracts (``requires`` / ``ensures``) -- Rattle-style.

Why this module exists
----------------------
Agent1 states its safety rules in prose.  ``path_utils.normalize_path`` says
"Resolved absolute Path guaranteed to be within workspace_root", ``habits``
says "mining never raises", ``decisions`` says a canonical path "never
escapes the root".  That prose is a contract, but nothing executes it: the
rule is only enforced where a separate test happens to remember it.

The Rattle language (https://github.com/rattle-dev/rattle) makes this a
first-class idea.  A Rattle function carries a ``requires`` clause (what the
caller must prove) and an ``ensures`` clause (what the callee then
guarantees).  The compiler lifts both into proof obligations over the
function's body, so a contract is *checked* rather than *described*.

This module brings the same shape of declaration to Python, adapted to what
Python can honestly offer:

* a ``@contract(...)`` decorator attaches clauses to a function;
* each clause is a real predicate, so the check cannot drift from the text;
* a violated clause raises :class:`ContractViolation` naming the function, the
  kind (``requires`` / ``ensures``) and the clause text;
* a clause may carry a **name** (``ensures hit { .. }`` in Rattle), so a
  function with several ``ensures`` says which one broke;
* an ``ensures`` clause may take ``old``, the arguments as they were on entry
  (Rattle's ``x.old`` / ``now.x``), so a clause can compare before and after;
* checking can be switched off for a hot path, because unlike Rattle this
  check costs time at RUN time (see "Honesty about the difference" below).

Honesty about the difference
----------------------------
Rattle proves the obligation at compile time, so its guarantees ship with zero
run-time cost and hold for inputs the tests never try.  A Python decorator
checks a concrete call at run time: it catches the case that actually ran.  So
this module is a better *audit harness*, not a proof.  It is most useful where
a rule is security-relevant and easy to regress -- workspace containment,
"never raises", "returns a sorted list" -- and where a test would otherwise
have to reconstruct the same predicate by hand.

Usage
-----
::

    from agent_core.contracts import Clause, contract

    @contract(
        requires=Clause(lambda workspace_root: bool(workspace_root),
                        "workspace_root is set"),
        ensures=Clause(lambda result: Path(result).is_absolute(),
                       "result is an absolute path"),
    )
    def normalize_path(raw: str, workspace_root: Path) -> Path:
        ...

A function with several ``ensures`` can name them, as Rattle does:

    @contract(ensures=[
        Clause(lambda old, result: len(result) <= len(old["items"]),
               "the list did not grow", name="no-growth"),
        Clause(lambda result: result == sorted(result),
               "result is sorted", name="sorted"),
    ])
    def sift(items: list[int]) -> list[int]:
        ...

``requires`` predicates see the call's bound arguments, under their parameter
names.  ``ensures`` predicates see the same arguments plus ``result``, the
returned value, and ``old`` -- a mapping of the arguments as they were on
entry, so ``old["items"]`` is the list before the body could mutate it.
Either may be a single callable, a :class:`Clause`, or a sequence of them.

Set ``AGENT_CONTRACTS=0`` in the environment to disable checking for the whole
process (the clauses stay declared and are still introspectable through
:func:`contracts_of`).
"""

from __future__ import annotations

import copy
import functools
import inspect
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .exceptions import AgentBaseError

#: Environment variable that turns contract checking off for the process.
CONTRACTS_ENV_VAR = "AGENT_CONTRACTS"

#: Bound parameters an ``ensures`` clause can always read.
RESULT_NAME = "result"

#: The arguments as they were on entry, for an ``ensures`` clause to compare
#: against.  Rattle spells this ``x.old`` (and ``x.now`` inside a clause).
OLD_NAME = "old"


def _accepted_names(predicate: Callable[..., Any]) -> frozenset[str] | None:
    """Parameter names *predicate* can be called with, or None for "any name".

    A clause names only the parameters it cares about -- ``lambda result: ..``
    against a four-argument function -- so the caller filters the bound call
    down to these names.  ``**kwargs`` (or an unreadable signature) means the
    predicate accepts everything.
    """
    try:
        signature = inspect.signature(predicate)
    except (TypeError, ValueError):
        return None
    names: set[str] = set()
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return None
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(name)
    return frozenset(names)


class ContractError(AgentBaseError):
    """Base class for contract machinery failures.

    Raised when a declared clause cannot be evaluated at all.  It is distinct
    from :class:`ContractViolation`, which means the clause ran and the rule
    was broken -- a broken clause is a defect in the contract, not in the call.
    """


class ContractViolation(ContractError):
    """A declared contract clause did not hold.

    Attributes:
        function: Qualified name of the function whose contract failed.
        kind: ``"requires"`` (the caller broke it) or ``"ensures"`` (the body
            broke it).
        clause: Human-readable text of the clause that failed.
        name: The clause's label when it declared one, else ``""``.
    """

    def __init__(
        self,
        function: str,
        kind: str,
        clause: str,
        name: str = "",
    ) -> None:
        self.function = function
        self.kind = kind
        self.clause = clause
        self.name = name
        label = f"{name}: {clause}" if name else clause
        super().__init__(f"{function}: {kind} clause violated -- {label}")


@dataclass(frozen=True)
class Clause:
    """One contract clause: an executable predicate plus its stated text.

    ``text`` is what a reader sees in the error message, so it should say the
    rule in words even when the reader cannot see the predicate.  An empty
    ``text`` falls back to the predicate's own name.

    ``name`` is Rattle's clause label (``ensures hit { .. }`` / ``ensures miss
    { .. }``).  It matters when a function declares several clauses of the same
    kind: the violation message then says *which* promise broke, instead of
    showing one of several texts.
    """

    predicate: Callable[..., bool]
    text: str = ""
    name: str = ""
    # Parameter names the predicate accepts, resolved once at construction:
    # inspect.signature is far too slow to repeat on every checked call.
    _names: frozenset[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_names", _accepted_names(self.predicate))

    def describe(self) -> str:
        """Return the clause text, or the predicate name when no text is set."""
        if self.text:
            return self.text
        name = getattr(self.predicate, "__name__", "")
        if name and name != "<lambda>":
            return name
        return repr(self.predicate)

    def label(self) -> str:
        """Return ``name: text`` when the clause is named, else just the text."""
        text = self.describe()
        return f"{self.name}: {text}" if self.name else text

    def check(self, bound: dict[str, Any]) -> bool:
        """Evaluate the predicate against *bound* and return its truthiness.

        Only the arguments the predicate actually names are passed, so a clause
        stays readable (``lambda result: ..``) on a function with many
        parameters.  A predicate that cannot be evaluated at all is treated as a
        broken clause: :class:`ContractError` (not ``TypeError``) is raised, so
        the function's own ``TypeError`` is never masked.
        """
        names = self._names
        args = bound if names is None else {
            key: value for key, value in bound.items() if key in names
        }
        try:
            return bool(self.predicate(**args))
        except ContractError:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken clause is a ContractError
            raise ContractError(
                f"{self.describe()!r} could not be evaluated: {exc}"
            ) from exc


def _as_clauses(value: Any) -> tuple[Clause, ...]:
    """Normalize the ``requires``/``ensures`` argument into a clause tuple."""
    if value is None:
        return ()
    if isinstance(value, Clause):
        return (value,)
    if callable(value):
        return (Clause(value),)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        clauses: list[Clause] = []
        for item in value:
            clauses.extend(_as_clauses(item))
        return tuple(clauses)
    raise TypeError("contract clauses must be a callable, a Clause, or a sequence")


def _enabled() -> bool:
    """True when contract checking is active for this process."""
    raw = os.environ.get(CONTRACTS_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _bind(signature: inspect.Signature, args: tuple[Any, ...],
          kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """Bind a call to parameter names, with defaults applied.

    Returns ``None`` when the call does not match the signature.  The wrapper
    then skips the clauses entirely and calls the function, so Python raises
    its own ``TypeError`` -- a malformed call must not be reported as a broken
    contract.
    """
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    return dict(bound.arguments)


def _snapshot(bound: dict[str, Any]) -> dict[str, Any]:
    """Freeze the bound arguments for an ``ensures`` clause to compare against.

    Deep-copies each value so a mutated list or dict still reads as it did on
    entry.  A value that cannot be copied is kept by reference -- a clause that
    inspects an uncopyable object is still better served than a call that dies
    in the contract layer.
    """
    frozen: dict[str, Any] = {}
    for key, value in bound.items():
        try:
            frozen[key] = copy.deepcopy(value)
        except Exception:  # noqa: BLE001 - uncopyable value stays by reference
            frozen[key] = value
    return frozen


def contract(
    requires: Any = None,
    ensures: Any = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare ``requires`` / ``ensures`` clauses on the decorated function.

    ``requires`` clauses run before the call and see the arguments.  ``ensures``
    clauses run after a normal return and see the arguments plus ``result``.
    A clause that names ``old`` also sees the arguments as they were on entry,
    so "the list kept its length" and "the count did not go down" can be
    stated directly.  An exception from the body skips the ``ensures`` check,
    because there is no result to constrain.  Async functions are supported.
    """
    req_clauses = _as_clauses(requires)
    ens_clauses = _as_clauses(ensures)

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(func)
        qualname = getattr(func, "__qualname__", getattr(func, "__name__", "?"))

        def run_requires(bound: dict[str, Any]) -> None:
            for clause in req_clauses:
                if not clause.check(bound):
                    raise ContractViolation(
                        qualname, "requires", clause.describe(), clause.name
                    )

        def run_ensures(
            bound: dict[str, Any],
            result: Any,
            before: dict[str, Any] | None = None,
        ) -> None:
            with_result = dict(bound)
            with_result[RESULT_NAME] = result
            if before is not None:
                with_result[OLD_NAME] = before
            for clause in ens_clauses:
                if not clause.check(with_result):
                    raise ContractViolation(
                        qualname, "ensures", clause.describe(), clause.name
                    )

        # Only pay for the snapshot when a clause actually names ``old``: a
        # deep copy of every argument is not free, and most clauses do not
        # compare against the pre-call state.
        wants_old = any(
            clause._names is None or OLD_NAME in clause._names
            for clause in ens_clauses
        )

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = _bind(signature, args, kwargs) if _enabled() else None
                if bound is None:
                    return await func(*args, **kwargs)
                run_requires(bound)
                before = _snapshot(bound) if wants_old else None
                result = await func(*args, **kwargs)
                run_ensures(bound, result, before)
                return result

            wrapper: Any = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = _bind(signature, args, kwargs) if _enabled() else None
                if bound is None:
                    return func(*args, **kwargs)
                run_requires(bound)
                before = _snapshot(bound) if wants_old else None
                result = func(*args, **kwargs)
                run_ensures(bound, result, before)
                return result

            wrapper = sync_wrapper

        # Keep the declaration reachable for audits and documentation tools.
        wrapper.__contracts__ = {  # type: ignore[attr-defined]
            "requires": req_clauses,
            "ensures": ens_clauses,
        }
        return wrapper

    return decorate


def contracts_of(func: Callable[..., Any]) -> dict[str, tuple[Clause, ...]]:
    """Return the declared clauses of *func*, or empty tuples when it has none."""
    declared = getattr(func, "__contracts__", None)
    if not declared:
        return {"requires": (), "ensures": ()}
    return {
        "requires": tuple(declared.get("requires", ())),
        "ensures": tuple(declared.get("ensures", ())),
    }


def contract_text(func: Callable[..., Any]) -> str:
    """Render a function's clauses as ``requires``/``ensures`` lines for docs.

    A named clause renders as Rattle writes it: ``ensures hit { .. }``.  An
    unnamed clause falls back to ``ensures { .. }``.
    """
    clauses = contracts_of(func)
    lines: list[str] = []
    for kind in ("requires", "ensures"):
        for clause in clauses[kind]:
            label = f" {clause.name}" if clause.name else ""
            lines.append(f"{kind}{label} {{ {clause.describe()} }}")
    return "\n".join(lines)
