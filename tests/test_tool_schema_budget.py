"""Keep the tool-schema prefill cost from creeping back up.

Every tool schema is re-sent to the provider on EVERY request, and there is no
provider-side prompt caching in this project (``llm/prompt_cache.py`` is a
template store, not a KV cache).  So the serialised schema list is a fixed
prefill tax paid on each turn — it competed with a 15k-char history budget
while costing more than it.

These tests do not try to make the schemas short; they protect against the
specific defect class that made them fat: text that carries no information
because it is already present somewhere else in the same schema (an ``action``
description that re-enumerates its own ``enum``, a parameter description that
repeats the tool description).  Such prose costs tokens on every request and
teaches the model nothing new.
"""

from __future__ import annotations

import json

import pytest

from agent_core.tool_schemas import NLP_TOOL_NAMES, NLP_TOOL_SCHEMAS

#: Ceiling for the whole serialised schema list, in characters.  The list was
#: ~24.3k chars before the 2026 cleanup; this leaves a little headroom for new
#: tools while still failing if descriptions balloon again.
_SCHEMA_CHAR_BUDGET = 24_000


def _schemas() -> dict[str, dict]:
    return {t["function"]["name"]: t["function"] for t in NLP_TOOL_SCHEMAS}


def test_schema_list_fits_prefill_budget() -> None:
    """The serialised schema list must stay inside its token budget."""
    size = len(json.dumps(NLP_TOOL_SCHEMAS))
    assert size < _SCHEMA_CHAR_BUDGET, (
        f"tool schemas serialise to {size} chars (~{size // 4} tokens), over the "
        f"{_SCHEMA_CHAR_BUDGET}-char budget. Trim redundant description text "
        "rather than raising this number."
    )


def test_every_tool_has_a_description() -> None:
    """A schema without a description cannot be selected correctly."""
    missing = [
        n
        for n, s in _schemas().items()
        if not (s.get("description") or "").strip()
    ]
    assert not missing, f"tools with no description: {missing}"


def test_hue_action_description_does_not_restate_its_enum() -> None:
    """``hue_control.action`` must not re-list the values already in ``enum``.

    The description used to read "Action to perform: list_lights, get_light,
    set_light, color_capabilities, set_color, or set_color_named." directly
    below an ``enum`` carrying exactly those six strings — the enum is the
    machine-readable contract and is sent alongside, so the sentence was pure
    prefill cost on every request.

    This is deliberately scoped to this one tool. A general "description must
    not mention its enum" rule is wrong: short enums (``jev_decide.strategy``,
    ``speculate.judge``) legitimately spend words explaining what each value
    MEANS, which the bare enum cannot convey. A long enum is a plain list, and
    there the restatement is waste.
    """
    schema = _schemas()["hue_control"]
    action = schema["parameters"]["properties"]["action"]
    enum = action["enum"]
    desc = action["description"]

    restated = [v for v in enum if v in desc]
    assert len(restated) < len(enum), (
        "hue_control.action restates its whole enum in prose; the enum already "
        f"sends those values. Restated: {restated}"
    )


def test_schemas_are_json_serialisable_and_stable() -> None:
    """Schemas must round-trip through JSON unchanged (they go over the wire)."""
    for name, schema in _schemas().items():
        assert json.loads(json.dumps(schema)) == schema, f"{name} not JSON-stable"


def test_declared_names_match_schemas() -> None:
    """``NLP_TOOL_NAMES`` must mirror the schema list exactly."""
    assert NLP_TOOL_NAMES == frozenset(s["function"]["name"] for s in NLP_TOOL_SCHEMAS)


@pytest.mark.parametrize(
    "name",
    ["merge", "run", "git", "read", "search", "hue_control"],
)
def test_hot_tools_keep_their_actionable_contract(name: str) -> None:
    """The big tools must keep a well-formed, actionable contract.

    Not every hot tool has a required parameter — ``read`` is legitimately
    all-optional (``path``/``paths``, ``offset``/``limit`` all default). What
    must hold is that anything DECLARED required is actually declared as a
    property, so the model is never asked for a field the schema does not
    define.
    """
    schema = _schemas()[name]
    params = schema["parameters"]
    required = params.get("required") or []
    for req in required:
        assert req in params["properties"], f"{name} requires undeclared '{req}'"
    assert schema["description"].strip(), f"{name} lost its description"
    assert params.get("properties"), f"{name} advertises no parameters"
