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

``requires`` predicates see the call's bound arguments, under their parameter
names.  ``ensures`` predicates see the same arguments plus ``result``, the
returned value.  Either may be a single callable, a :class:`Clause`, or a
sequence of them.

Set ``AGENT_CONTRACTS=0`` in the environment to disable checking for the whole
process (the clauses stay declared and are still introspectable through
:func:`contracts_of`).
"""

from __future__ import annotations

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
    """

    def __init__(self, function: str, kind: str, clause: str) -> None:
        self.function = function
        self.kind = kind
        self.clause = clause
        super().__init__(
            f"{function}: {kind} clause violated -- {clause}"
        )


@dataclass(frozen=True)
class Clause:
    """One contract clause: an executable predicate plus its stated text.

    ``text`` is what a reader sees in the error message, so it should say the
    rule in words even when the reader cannot see the predicate.  An empty
    ``text`` falls back to the predicate's own name.
    """

    predicate: Callable[..., bool]
    text: str = ""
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


def contract(
    requires: Any = None,
    ensures: Any = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare ``requires`` / ``ensures`` clauses on the decorated function.

    ``requires`` clauses run before the call and see the arguments.  ``ensures``
    clauses run after a normal return and see the arguments plus ``result``.
    An exception from the body skips the ``ensures`` check, because there is no
    result to constrain.  Async functions are supported.
    """
    req_clauses = _as_clauses(requires)
    ens_clauses = _as_clauses(ensures)

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(func)
        qualname = getattr(func, "__qualname__", getattr(func, "__name__", "?"))

        def run_requires(bound: dict[str, Any]) -> None:
            for clause in req_clauses:
                if not clause.check(bound):
                    raise ContractViolation(qualname, "requires", clause.describe())

        def run_ensures(bound: dict[str, Any], result: Any) -> None:
            with_result = dict(bound)
            with_result[RESULT_NAME] = result
            for clause in ens_clauses:
                if not clause.check(with_result):
                    raise ContractViolation(qualname, "ensures", clause.describe())

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = _bind(signature, args, kwargs) if _enabled() else None
                if bound is None:
                    return await func(*args, **kwargs)
                run_requires(bound)
                result = await func(*args, **kwargs)
                run_ensures(bound, result)
                return result

            wrapper: Any = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound = _bind(signature, args, kwargs) if _enabled() else None
                if bound is None:
                    return func(*args, **kwargs)
                run_requires(bound)
                result = func(*args, **kwargs)
                run_ensures(bound, result)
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
    """Render a function's clauses as ``requires``/``ensures`` lines for docs."""
    clauses = contracts_of(func)
    lines: list[str] = []
    for kind in ("requires", "ensures"):
        for clause in clauses[kind]:
            lines.append(f"{kind} {{ {clause.describe()} }}")
    return "\n".join(lines)
