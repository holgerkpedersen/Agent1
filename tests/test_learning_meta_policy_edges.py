"""Edge-case contract tests for ``agent_core.llm.learning`` (meta-policy loop).

``tests/test_learning_wiring.py`` and ``tests/test_cost_aware_router.py`` cover
the happy paths of the meta-policy loop.  This module pins the branches those
suites never reach — the "never raises" contract, the corrupt/partial state
file handling, the cost-adjustment paths and the budget gate:

1. ``_state_path`` resolves to the active session's ``meta_policy_path``.
2. ``load_weights`` ignores a non-dict ``weights`` payload, skips malformed
   entries (non-numeric weight, unknown profile) and survives corrupt JSON.
3. ``save_weights`` never raises when the write fails (parent is a file).
4. ``profile_type_for_name`` falls back to the underscore form and returns
   ``None`` for an unknown custom profile.
5. ``record_turn_outcome`` uses provider metrics for token/cost accounting,
   evolves + persists the weights every ``EVOLVE_EVERY`` turns, and never
   raises when recording breaks.
6. ``recommend_profile`` returns ``None`` when the session budget is exceeded
   (cap set AND reached), when the alternative scores worse, and when the
   evolver breaks.
7. ``_cost_adjust_score`` averages recorded cost entries across task types and
   falls back to pure weight when profile metadata is unavailable.

Everything writes into ``tmp_path`` and monkeypatches the module singletons.
"""

from __future__ import annotations

import importlib.util
import json
from types import SimpleNamespace
from typing import Any

import pytest

import agent_core.llm.learning as learning
from agent_core.llm.llm_types import ProfileType
from agent_core.llm.meta_policy import MetaPolicyEvolver
from agent_core.llm.metrics_tracker import MetricsTracker
from agent_core.llm.provider import ResponseMetrics
from agent_core.llm.router import SessionBudget
from agent_core.llm.task_type import infer_task_type

#: An input the task-type classifier maps to IMPLEMENT (see TASK_PROFILE_MAP).
IMPLEMENT_INPUT = "implement a new function in the parser"
#: An input the classifier maps to ANALYZE.
ANALYZE_INPUT = "analyze the architecture of the module"


def _sandbox(tmp_path, monkeypatch) -> MetricsTracker:
    """Isolated METRICS/EVOLVER plus a tmp state file for every test."""
    metrics = MetricsTracker()
    monkeypatch.setattr(learning, "METRICS", metrics)
    monkeypatch.setattr(learning, "EVOLVER", MetaPolicyEvolver())
    monkeypatch.setattr(
        learning, "_state_path", lambda: str(tmp_path / "meta_policy.json")
    )
    monkeypatch.setattr(learning, "_weights_loaded", False)
    monkeypatch.setattr(learning, "_turns_since_evolve", 0)
    monkeypatch.setattr(learning, "_session_budget", SessionBudget())
    return metrics


# ---------------------------------------------------------------------------
# 1. _state_path resolves through the session context
# ---------------------------------------------------------------------------


def test_state_path_resolves_to_the_session_meta_policy_path(tmp_path):
    """The REAL ``_state_path`` (not the conftest redirect) uses current_paths.

    Loaded as a throwaway module so the conftest monkeypatch on the live
    module stays untouched; ``_state_path`` only reads, it never writes.
    """
    spec = importlib.util.spec_from_file_location(
        "_learning_fresh_for_state_path", learning.__file__
    )
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)

    from agent_core.session.context import current_paths

    assert fresh._state_path() == str(current_paths().meta_policy_path)
    assert fresh._state_path().endswith("meta_policy.json")


# ---------------------------------------------------------------------------
# 2. load_weights tolerates a hostile state file
# ---------------------------------------------------------------------------


def test_load_weights_ignores_a_non_dict_weights_payload(tmp_path, monkeypatch):
    """``{"weights": "nope"}`` leaves the evolved weights at their defaults."""
    _sandbox(tmp_path, monkeypatch)
    (tmp_path / "meta_policy.json").write_text(
        json.dumps({"weights": "not-a-dict", "updated": "2026-01-01T00:00:00"}),
        encoding="utf-8",
    )

    learning.load_weights()

    assert learning.EVOLVER.get_preference_scores() == {
        ProfileType.FAST_CODEGEN: 1.0,
        ProfileType.DEEP_ANALYSIS: 1.0,
        ProfileType.PRECISE: 1.0,
    }


def test_load_weights_skips_malformed_entries_and_keeps_the_valid_ones(
    tmp_path, monkeypatch
):
    """A bad weight or an unknown profile is skipped; valid entries survive."""
    _sandbox(tmp_path, monkeypatch)
    (tmp_path / "meta_policy.json").write_text(
        json.dumps(
            {
                "weights": {
                    "fast_codegen": "not-a-number",  # float() raises ValueError
                    "totally_unknown_profile": 1.5,  # ProfileType() raises ValueError
                    "precise": 0.5,
                }
            }
        ),
        encoding="utf-8",
    )

    learning.load_weights()

    scores = learning.EVOLVER.get_preference_scores()
    assert scores[ProfileType.PRECISE] == pytest.approx(0.5)
    # The two malformed entries were skipped, not applied.
    assert scores[ProfileType.FAST_CODEGEN] == pytest.approx(1.0)
    assert scores[ProfileType.DEEP_ANALYSIS] == pytest.approx(1.0)


def test_load_weights_survives_corrupt_json(tmp_path, monkeypatch):
    """A truncated file must not raise and must leave the defaults intact."""
    _sandbox(tmp_path, monkeypatch)
    (tmp_path / "meta_policy.json").write_text("{not json", encoding="utf-8")

    learning.load_weights()  # must not raise

    assert learning.EVOLVER.get_preference_scores()[ProfileType.PRECISE] == 1.0


# ---------------------------------------------------------------------------
# 3. save_weights never raises
# ---------------------------------------------------------------------------


def test_save_weights_never_raises_when_the_write_fails(tmp_path, monkeypatch):
    """An unwritable target path is swallowed (observability must not break turns)."""
    _sandbox(tmp_path, monkeypatch)
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a directory", encoding="utf-8")
    monkeypatch.setattr(
        learning, "_state_path", lambda: str(blocker / "meta_policy.json")
    )

    learning.save_weights()  # must not raise

    # Nothing was written through the blocker.
    assert blocker.read_text(encoding="utf-8") == "i am a file, not a directory"


# ---------------------------------------------------------------------------
# 4. profile_type_for_name fallback
# ---------------------------------------------------------------------------


def test_profile_type_for_name_underscore_fallback_and_unknown_profile():
    """The underscore form maps to the enum; an unknown name returns None."""
    assert learning.profile_type_for_name("fast_codegen") == ProfileType.FAST_CODEGEN
    assert learning.profile_type_for_name("deep_analysis") == (
        ProfileType.DEEP_ANALYSIS
    )
    assert learning.profile_type_for_name("my-custom-profile") is None


# ---------------------------------------------------------------------------
# 5. record_turn_outcome
# ---------------------------------------------------------------------------


def test_record_turn_outcome_uses_provider_metrics_for_token_and_cost_accounting(
    tmp_path, monkeypatch
):
    """Provider metrics feed ``record_turn`` (tokens + cost), not bare success."""
    metrics = _sandbox(tmp_path, monkeypatch)
    provider = SimpleNamespace(
        last_response_metrics=ResponseMetrics(
            prompt_tokens=100, completion_tokens=50, latency_ms=2000, cost=0.01
        )
    )

    learning.record_turn_outcome(
        IMPLEMENT_INPUT,
        profile_name="fast-codegen",
        success=True,
        latency_seconds=2.0,
        provider=provider,
    )

    key = (infer_task_type(IMPLEMENT_INPUT).value, ProfileType.FAST_CODEGEN.value)
    assert metrics._success_counts[key] == 1
    assert metrics._token_counts[key] == 150  # 100 prompt + 50 completion
    assert metrics._costs[key] == pytest.approx(0.01)
    assert metrics._cost_entries[key] == 1


def test_record_turn_outcome_evolves_and_persists_every_evolve_every_turns(
    tmp_path, monkeypatch
):
    """Weights are evolved and written to meta_policy.json at the threshold."""
    _sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(learning, "EVOLVE_EVERY", 2)

    calls: list[int] = []
    original_update = learning.EVOLVER.update_weights

    def spy(tracker: Any) -> dict:
        calls.append(1)
        return original_update(tracker)

    monkeypatch.setattr(learning.EVOLVER, "update_weights", spy)

    learning.record_turn_outcome(
        IMPLEMENT_INPUT, profile_name="fast-codegen", success=True
    )
    # Below the threshold: nothing evolved, nothing written.
    assert calls == []
    assert not (tmp_path / "meta_policy.json").exists()

    learning.record_turn_outcome(
        IMPLEMENT_INPUT, profile_name="fast-codegen", success=True
    )

    assert calls == [1]
    assert learning._turns_since_evolve == 0
    payload = json.loads((tmp_path / "meta_policy.json").read_text(encoding="utf-8"))
    assert set(payload["weights"]) == {
        "fast_codegen",
        "deep_analysis",
        "precise",
    }
    assert "updated" in payload


def test_record_turn_outcome_never_raises_when_recording_breaks(
    tmp_path, monkeypatch
):
    """A broken METRICS object must not kill the chat turn."""
    _sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(learning, "METRICS", object())  # no record_* methods

    learning.record_turn_outcome(
        IMPLEMENT_INPUT, profile_name="fast-codegen", success=True
    )  # must not raise


# ---------------------------------------------------------------------------
# 6. recommend_profile: budget gate, worse alternative, broken evolver
# ---------------------------------------------------------------------------


def test_recommend_profile_returns_none_when_the_budget_cap_is_exceeded(
    tmp_path, monkeypatch
):
    """A REACHED cap (not just a spent total) suppresses the suggestion."""
    _sandbox(tmp_path, monkeypatch)
    budget = SessionBudget(cap=1.0)
    budget.add_usage(cost=2.0, tokens=1000)
    assert budget.exceeded()
    monkeypatch.setattr(learning, "_session_budget", budget)

    assert (
        learning.recommend_profile(IMPLEMENT_INPUT, current_profile_name=None) is None
    )


def test_recommend_profile_returns_none_when_the_alternative_scores_worse(
    tmp_path, monkeypatch
):
    """ANALYZE maps to deep-analysis (expensive), so a precise run stays put."""
    _sandbox(tmp_path, monkeypatch)

    # deep-analysis cost-adj = 1.6, precise cost-adj = 10.0 with default weights.
    assert (
        learning.recommend_profile(ANALYZE_INPUT, current_profile_name="precise")
        is None
    )


def test_recommend_profile_never_raises_when_the_evolver_breaks(
    tmp_path, monkeypatch
):
    """A failing evolver yields ``None`` instead of an exception."""
    _sandbox(tmp_path, monkeypatch)

    def boom() -> dict:
        raise RuntimeError("evolver exploded")

    monkeypatch.setattr(learning.EVOLVER, "get_preference_scores", boom)

    assert learning.recommend_profile(IMPLEMENT_INPUT) is None


# ---------------------------------------------------------------------------
# 7. _cost_adjust_score cost entries + pure-weight fallback
# ---------------------------------------------------------------------------


def test_cost_adjust_score_averages_recorded_cost_entries_across_task_types(
    tmp_path, monkeypatch
):
    """Two task types with cost data are averaged, then weight/cost is returned."""
    metrics = _sandbox(tmp_path, monkeypatch)
    metrics._costs[("implement", "fast_codegen")] = 0.02
    metrics._cost_entries[("implement", "fast_codegen")] = 2  # avg 0.01
    metrics._costs[("fix", "fast_codegen")] = 0.06
    metrics._cost_entries[("fix", "fast_codegen")] = 2  # avg 0.03

    # Running mean across the two task types = (0.01 + 0.03) / 2 = 0.02.
    assert learning._cost_adjust_score(ProfileType.FAST_CODEGEN, 1.0) == (
        pytest.approx(1.0 / 0.02)
    )


def test_cost_adjust_score_falls_back_to_pure_weight_when_metadata_is_missing(
    tmp_path, monkeypatch
):
    """No cost entries AND a failing profile lookup returns the raw weight."""
    _sandbox(tmp_path, monkeypatch)

    def boom(name: str) -> Any:
        raise LookupError(name)

    monkeypatch.setattr(learning, "get_profile", boom)

    assert learning._cost_adjust_score(ProfileType.FAST_CODEGEN, 0.7) == (
        pytest.approx(0.7)
    )
