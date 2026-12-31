"""Tests for the Rattle-style ``requires``/``ensures`` contract layer.

These pin the behaviour that makes the layer trustworthy: a broken clause must
raise (never pass silently), the message must name the clause, checking must be
switchable off, and the live security contract on
``agent_core.security.path_utils.normalize_path`` must stay attached.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_core.contracts import (
    CONTRACTS_ENV_VAR,
    Clause,
    ContractViolation,
    contract,
    contract_text,
    contracts_of,
)


# ---------------------------------------------------------------------------
# requires
# ---------------------------------------------------------------------------


def test_requires_passes_and_returns_the_value() -> None:
    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def double(x: int) -> int:
        return x * 2

    assert double(3) == 6


def test_requires_violation_raises_naming_the_clause() -> None:
    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def double(x: int) -> int:
        return x * 2

    with pytest.raises(ContractViolation) as excinfo:
        double(-1)

    err = excinfo.value
    assert err.kind == "requires"
    assert err.clause == "x is positive"
    assert "double" in err.function
    assert "x is positive" in str(err)


def test_requires_blocks_the_body_from_running() -> None:
    ran = False

    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def side_effect(x: int) -> int:
        nonlocal ran
        ran = True
        return x

    with pytest.raises(ContractViolation):
        side_effect(-5)

    assert ran is False, "a failed requires must stop the call before the body"


def test_requires_reads_keyword_and_defaulted_parameters() -> None:
    @contract(requires=Clause(lambda a, b: a > b, "a exceeds b"))
    def diff(a: int, b: int = 1) -> int:
        return a - b

    assert diff(a=5) == 4

    with pytest.raises(ContractViolation):
        diff(a=1)


# ---------------------------------------------------------------------------
# ensures
# ---------------------------------------------------------------------------


def test_ensures_sees_the_result() -> None:
    @contract(ensures=Clause(lambda result: result == 6, "result is 6"))
    def broken(x: int) -> int:
        return x

    with pytest.raises(ContractViolation) as excinfo:
        broken(1)

    assert excinfo.value.kind == "ensures"
    assert "result is 6" in str(excinfo.value)


def test_ensures_sees_arguments_and_result_together() -> None:
    @contract(ensures=Clause(lambda x, result: result == x * 2, "result doubles x"))
    def double(x: int) -> int:
        return x * 2

    assert double(4) == 8


def test_ensures_is_skipped_when_the_body_raises() -> None:
    @contract(ensures=Clause(lambda result: True, "never reached"))
    def raises(x: int) -> int:
        raise RuntimeError("body failure")

    with pytest.raises(RuntimeError, match="body failure"):
        raises(1)


def test_ensures_sees_a_none_result() -> None:
    @contract(ensures=Clause(lambda result: result is None, "returns None"))
    def nothing() -> None:
        return None

    assert nothing() is None


# ---------------------------------------------------------------------------
# declaration surface
# ---------------------------------------------------------------------------


def test_multiple_clauses_are_all_checked() -> None:
    @contract(
        requires=[
            Clause(lambda x: isinstance(x, int), "x is an int"),
            Clause(lambda x: x < 100, "x is under 100"),
        ],
        ensures=Clause(lambda result: result > 0, "result is positive"),
    )
    def clampish(x: int) -> int:
        return x

    assert clampish(5) == 5

    with pytest.raises(ContractViolation) as excinfo:
        clampish(500)
    assert excinfo.value.clause == "x is under 100"

    with pytest.raises(ContractViolation) as excinfo:
        clampish(-1)
    assert excinfo.value.clause == "result is positive"


def test_a_bare_callable_is_accepted_as_a_clause() -> None:
    def positive(x: int) -> bool:
        return x > 0

    @contract(requires=positive)
    def f(x: int) -> int:
        return x

    assert f(1) == 1
    with pytest.raises(ContractViolation):
        f(0)


def test_clause_text_falls_back_to_the_predicate_name() -> None:
    def is_even(x: int) -> bool:
        return x % 2 == 0

    clause = Clause(is_even)

    assert clause.describe() == "is_even"


def test_a_non_clause_argument_is_rejected() -> None:
    with pytest.raises(TypeError):
        contract(requires="x is positive")  # type: ignore[arg-type]


def test_a_malformed_call_still_raises_the_real_type_error() -> None:
    """A requires clause must not mask Python's own arity error."""

    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def one_arg(x: int) -> int:
        return x

    with pytest.raises(TypeError):
        one_arg(1, 2)  # type: ignore[call-arg]


def test_metadata_is_preserved() -> None:
    @contract(requires=Clause(lambda x: True, "always"))
    def documented(x: int) -> int:
        """Docstring survives."""
        return x

    assert documented.__name__ == "documented"
    assert documented.__doc__ == "Docstring survives."


def test_contracts_are_introspectable() -> None:
    @contract(
        requires=Clause(lambda x: x > 0, "x is positive"),
        ensures=Clause(lambda result: result > 0, "result is positive"),
    )
    def f(x: int) -> int:
        return x

    declared = contracts_of(f)
    assert [c.describe() for c in declared["requires"]] == ["x is positive"]
    assert [c.describe() for c in declared["ensures"]] == ["result is positive"]
    assert contract_text(f) == (
        "requires { x is positive }\nensures { result is positive }"
    )


def test_contracts_of_an_undecorated_function_is_empty() -> None:
    def plain(x: int) -> int:
        return x

    assert contracts_of(plain) == {"requires": (), "ensures": ()}
    assert contract_text(plain) == ""


# ---------------------------------------------------------------------------
# the off switch
# ---------------------------------------------------------------------------


def test_checking_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def double(x: int) -> int:
        return x * 2

    monkeypatch.setenv(CONTRACTS_ENV_VAR, "0")

    assert double(-1) == -2, "with checking off the body runs unchecked"


def test_switching_off_keeps_the_declaration(monkeypatch: pytest.MonkeyPatch) -> None:
    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def double(x: int) -> int:
        return x * 2

    monkeypatch.setenv(CONTRACTS_ENV_VAR, "0")

    assert len(contracts_of(double)["requires"]) == 1


def test_checking_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONTRACTS_ENV_VAR, raising=False)

    @contract(requires=Clause(lambda x: x > 0, "x is positive"))
    def double(x: int) -> int:
        return x * 2

    with pytest.raises(ContractViolation):
        double(-1)


# ---------------------------------------------------------------------------
# async functions
# ---------------------------------------------------------------------------


def test_async_functions_are_checked() -> None:
    @contract(
        requires=Clause(lambda x: x > 0, "x is positive"),
        ensures=Clause(lambda result: result == 4, "result is 4"),
    )
    async def double(x: int) -> int:
        return x * 2

    assert asyncio.run(double(2)) == 4

    with pytest.raises(ContractViolation):
        asyncio.run(double(-2))


# ---------------------------------------------------------------------------
# the live security contract
# ---------------------------------------------------------------------------


def test_normalize_path_carries_its_containment_contract() -> None:
    from agent_core.security import path_utils

    declared = contracts_of(path_utils.normalize_path)

    assert declared["ensures"], "the sandbox promise must be a declared clause"
    assert any(
        "inside workspace_root" in clause.describe() for clause in declared["ensures"]
    )


def test_normalize_path_contract_holds_on_a_real_call(tmp_path: Path) -> None:
    from agent_core.security.path_utils import normalize_path

    result = normalize_path(tmp_path, "notes.md")

    assert result.is_relative_to(tmp_path.resolve())


def test_normalize_path_contract_holds_for_a_dotdot_that_stays_inside(
    tmp_path: Path,
) -> None:
    from agent_core.security.path_utils import normalize_path

    (tmp_path / "sub").mkdir()
    result = normalize_path(tmp_path, "sub/../notes.md")

    assert result.is_relative_to(tmp_path.resolve())


def test_an_escaping_path_is_still_refused_before_ensures(
    tmp_path: Path,
) -> None:
    """The body raises, so the ensures clause never runs and cannot mask it."""
    from agent_core.security.path_utils import (
        SecurityViolationError,
        normalize_path,
    )

    with pytest.raises(SecurityViolationError):
        normalize_path(tmp_path, "../outside.txt")


def test_the_ensures_clause_catches_a_regressed_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the body stops enforcing containment, the declared clause fires.

    This is the Rattle promise made real: the sandbox rule lives in the
    contract, not only in the body's own check, so a body that regresses is
    caught by the ``ensures`` clause instead of by a security review.
    """
    from agent_core.contracts import ContractViolation
    from agent_core.security import path_utils

    # Simulate the regression: the body's own guard is removed.
    monkeypatch.setattr(
        path_utils, "_ensure_under_root", lambda root, candidate, original: None
    )

    with pytest.raises(ContractViolation) as excinfo:
        path_utils.normalize_path(tmp_path, "../escaped.txt")

    assert excinfo.value.kind == "ensures"
    assert "inside workspace_root" in str(excinfo.value)


def test_the_ensures_clause_is_exception_safe(tmp_path: Path) -> None:
    """A clause must answer False, not raise, when a path is uncomparable."""
    from agent_core.security import path_utils

    clause = contracts_of(path_utils.normalize_path)["ensures"][0]

    assert clause.check(
        {"workspace_root": tmp_path, "target_path": "x", "result": object()}
    ) is False


def test_a_clause_naming_fewer_parameters_still_checks(tmp_path: Path) -> None:
    """The live containment clause names 3 of normalize_path's 3 params plus result.

    More generally a clause names only what it reads: this pins that the
    bound-call filtering works on the real decorated function, not just on
    toy single-argument examples.
    """
    from agent_core.security.path_utils import normalize_path

    declared = contracts_of(normalize_path)["ensures"]
    assert declared, "normalize_path must keep its declared clause"

    result = normalize_path(tmp_path, "a.txt")
    assert declared[0].check(
        {"workspace_root": tmp_path, "target_path": "", "result": result,
         "unrelated": "ignored"}
    ) is True


def test_a_broken_clause_raises_contract_error_not_type_error() -> None:
    """A clause that cannot run is a ContractError, never a bare TypeError."""
    from agent_core.contracts import ContractError

    broken = Clause(lambda missing_name: missing_name > 0, "reads a name it needs")

    with pytest.raises(ContractError) as excinfo:
        broken.check({"x": 1})

    assert "could not be evaluated" in str(excinfo.value)


def test_the_clause_check_does_not_re_resolve_the_root(tmp_path: Path) -> None:
    """Repeated checks reuse the cached root resolution (no per-call stat)."""
    from agent_core.security import path_utils

    path_utils._resolved_root.cache_clear()
    clause = contracts_of(path_utils.normalize_path)["ensures"][0]
    resolved = tmp_path / "a.txt"

    for _ in range(5):
        assert clause.check(
            {"workspace_root": tmp_path, "target_path": "a.txt",
             "result": resolved}
        ) is True

    info = path_utils._resolved_root.cache_info()
    assert info.misses == 1, "the root must be resolved once, not per check"
    assert info.hits == 4
