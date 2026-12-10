"""Regression tests for episodic-memory retrieval over the trace corpus.

Pins harnessfix/{embed,episodes,retrieval}.py:
  - a successful trace compiles to exactly one Episode with the right
    problem/actions/outcome,
  - failed variants are excluded (tool_error kind, interrupted, guard without
    answer) while an answer-delivering guard run is KEPT (corpus._is_failed_trace),
  - EpisodeIndex.retrieve does hybrid filter+rank with a deterministic
    dependency-free embedder (no model download),
  - format_episodic_notes is "" when disabled or corpus-empty (prompt contract).

The real-corpus behaviour is covered by the disabled-default invariant; these
unit tests use synthetic traces so they run anywhere.
"""

import json
import os

import pytest

from harnessfix.episodes import (
    Episode,
    clear_episode_cache,
    extract_episode,
    successful_episodes,
)
from harnessfix.embed import HashEmbedder, build_embedder
from harnessfix.retrieval import EpisodeIndex, clear_index_cache, format_episodic_notes

TRACE_DIR = "reports"
TRACE_SUB = "traces"


def _trace(tmp_path, name, events):
    d = tmp_path / TRACE_DIR / TRACE_SUB
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return p


def _begin(task, text):
    return {
        "task_id": task,
        "ts": 1.0,
        "kind": "task_begin",
        "layer": "context",
        "user_input": text,
        "model": "m",
        "profile": "p",
    }


def _llm(task, text, n=1):
    return {
        "task_id": task,
        "ts": 2.0,
        "kind": "llm_response",
        "layer": "observability",
        "iteration": n,
        "text": text,
        "tool_calls_requested": 0,
    }


def _tool(task, tool, args, kind="tool_result", result="", exc="", msg=""):
    ev = {
        "task_id": task,
        "ts": 3.0,
        "kind": kind,
        "layer": "tool_interface",
        "tool": tool,
        "args_hash": json.dumps(args),
    }
    if kind == "tool_error":
        ev["exception"] = exc
        ev["message"] = msg
    else:
        ev["result"] = result
        ev["affected_files"] = args.get("path") and [args["path"]] or []
    return ev


def _loop_end(task, outcome):
    return {
        "task_id": task,
        "ts": 9.0,
        "kind": "loop_end",
        "layer": "lifecycle",
        "outcome": outcome,
    }


def _successful_events(task, problem, file="agent_core/foo.py", err=None):
    events = [
        _begin(task, problem),
        _tool(task, "write", {"path": file}, result="Written"),
        _tool(task, "run", {"command": "python foo.py"}, result=(err or "ok")),
        _llm(
            task,
            "Fixed "
            + (err or "it")
            + " by adjusting the import path and re-exporting the symbol.",
            n=3,
        ),
        _loop_end(task, "completed"),
    ]
    return events


class TestEpisodeExtraction:
    def test_successful_trace_yields_one_episode(self):
        from harnessfix.htir import compile_trace

        events = _successful_events(
            "t1",
            "ImportError: cannot import name 'keyboard' from 'ursina'",
            file="agent_core/foo.py",
            err="ImportError: cannot import name 'keyboard'",
        )
        import tempfile
        from pathlib import Path

        d = Path(tempfile.mkdtemp())
        p = _trace(d, "t1.jsonl", events)
        graph = compile_trace(p)
        ep = extract_episode(graph)
        assert isinstance(ep, Episode)
        assert ep.task_id == "t1"
        assert "ImportError" in ep.problem
        assert "foo" in ep.file_stems
        assert "ImportError" in ep.error_classes
        assert "write" in ep.actions_summary
        assert ep.outcome == "completed"
        assert len(ep.final_answer) >= 80

    def test_tool_error_trace_excluded(self, tmp_path):
        events = [
            _begin("t2", "fix the crash"),
            _tool(
                "t2",
                "run",
                {"command": "x"},
                kind="tool_error",
                exc="ImportError",
                msg="no module",
            ),
            _loop_end("t2", "error"),
        ]
        _trace(tmp_path, "t2.jsonl", events)
        eps = successful_episodes(str(tmp_path))
        assert eps == []

    def test_interrupted_trace_excluded(self, tmp_path):
        events = [
            _begin("t3", "task"),
            _tool("t3", "read", {"path": "a.py"}),
            _tool("t3", "edit", {"path": "a.py"}),
            _tool("t3", "run", {"path": "a.py"}),
        ]
        _trace(tmp_path, "t3.jsonl", events)
        assert successful_episodes(str(tmp_path)) == []

    def test_guard_without_answer_excluded(self, tmp_path):
        events = [
            _begin("t4", "task"),
            _tool("t4", "write", {"path": "b.py"}),
            _llm("t4", "short", n=1),
            _loop_end("t4", "stuck"),
        ]
        _trace(tmp_path, "t4.jsonl", events)
        assert successful_episodes(str(tmp_path)) == []

    def test_guard_with_answer_kept(self, tmp_path):
        events = [
            _begin("t5", "task"),
            _tool("t5", "write", {"path": "c.py"}),
            _llm(
                "t5",
                "I delivered the final answer with a full "
                "explanation of the fix and why it works.",
                n=2,
            ),
            _loop_end("t5", "stuck"),
        ]
        _trace(tmp_path, "t5.jsonl", events)
        eps = successful_episodes(str(tmp_path))
        assert len(eps) == 1
        assert eps[0].task_id == "t5"


class TestEmbedder:
    def test_hash_embedder_deterministic_and_normalized(self):
        e = HashEmbedder()
        a = e.from_string("ImportError cannot import name keyboard from ursina")
        b = e.from_string("ImportError cannot import name keyboard from ursina")
        assert a.shape == (384,)
        assert abs(float(a.dot(b)) - 1.0) < 1e-9
        import numpy as np

        assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-9

    def test_similar_texts_rank_above_dissimilar(self):
        e = HashEmbedder()
        q = e.from_string("ImportError: cannot import name 'keyboard' from 'ursina'")
        sim = e.from_string(
            "ImportError cannot import name keyboard from ursina module"
        )
        diff = e.from_string("the weather today is sunny and warm outside")
        assert float(q.dot(sim)) > float(q.dot(diff))

    def test_build_embedder_default_is_hash(self):
        assert isinstance(build_embedder(None), HashEmbedder)
        assert isinstance(build_embedder(""), HashEmbedder)


class TestEpisodeIndex:
    def _index(self, tmp_path):
        ev_a = _successful_events(
            "a",
            "ImportError: cannot import name 'keyboard' from 'ursina'",
            file="agent_core/foo.py",
            err="ImportError: cannot import name 'keyboard'",
        )
        ev_b = _successful_events(
            "b",
            "TypeError: unsupported operand type for +: 'int' and 'str'",
            file="agent_core/bar.py",
            err="TypeError: unsupported operand",
        )
        _trace(tmp_path, "a.jsonl", ev_a)
        _trace(tmp_path, "b.jsonl", ev_b)
        eps = successful_episodes(str(tmp_path))
        return EpisodeIndex(eps, embedder=HashEmbedder()), eps

    def test_retrieve_fix_filters_by_error_class(self, tmp_path):
        idx, eps = self._index(tmp_path)
        out = idx.retrieve(
            "ImportError: cannot import name 'keyboard' from 'ursina'", mode="fix", k=3
        )
        assert out
        assert all("ImportError" in ec for ec in (e.error_classes for e in out))
        assert out[0].task_id == "a"

    def test_retrieve_fix_filters_by_file_stem(self, tmp_path):
        idx, eps = self._index(tmp_path)
        out = idx.retrieve("fix foo.py which has an ImportError", mode="fix", k=3)
        assert out[0].task_id == "a"

    def test_retrieve_implement_pure_semantic(self, tmp_path):
        idx, eps = self._index(tmp_path)
        out = idx.retrieve(
            "TypeError about operand types on bar", mode="implement", k=3
        )
        assert out[0].task_id == "b"

    def test_retrieve_empty_corpus(self):
        idx = EpisodeIndex([], embedder=HashEmbedder())
        assert idx.retrieve("anything", mode="fix") == []


class TestFormatNotes:
    def test_disabled_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AGENT_RAG_EPISODES", raising=False)
        _trace(
            tmp_path,
            "a.jsonl",
            _successful_events("a", "ImportError in foo", file="agent_core/foo.py"),
        )
        assert (
            format_episodic_notes(
                "ImportError in foo", mode="fix", workspace=str(tmp_path)
            )
            == ""
        )

    def test_enabled_returns_block(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENT_RAG_EPISODES", "1")
        clear_index_cache()
        _trace(
            tmp_path,
            "a.jsonl",
            _successful_events(
                "a",
                "ImportError: cannot import name 'keyboard' from 'ursina'",
                file="agent_core/foo.py",
                err="ImportError: cannot import name 'keyboard'",
            ),
        )
        block = format_episodic_notes(
            "ImportError: cannot import name 'keyboard' from 'ursina'",
            mode="fix",
            workspace=str(tmp_path),
            embedder=HashEmbedder(),
        )
        assert block.startswith("\n## SUCCESSFUL RUN EXAMPLES")
        assert "keyboard" in block
        clear_index_cache()

    def test_empty_corpus_returns_empty_even_if_enabled(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENT_RAG_EPISODES", "1")
        clear_index_cache()
        assert (
            format_episodic_notes(
                "x", mode="fix", workspace=str(tmp_path), embedder=HashEmbedder()
            )
            == ""
        )
        clear_index_cache()

    def test_command_shaped_multiline_query(self, tmp_path, monkeypatch):
        # Mirrors the exact shape fix_cmd.py passes: error msg + rel path +
        # traceback text, all on one multi-line string.
        monkeypatch.setenv("AGENT_RAG_EPISODES", "1")
        clear_index_cache()
        _trace(
            tmp_path,
            "a.jsonl",
            _successful_events(
                "a",
                "ImportError: cannot import name 'keyboard' from 'ursina'",
                file="agent_core/foo.py",
                err="ImportError: cannot import name 'keyboard'",
            ),
        )
        query = (
            "ImportError: cannot import name 'keyboard' from 'ursina'\n"
            "agent_core/foo.py\n"
            'Traceback (most recent call last):\n  File "agent_core/foo.py", line 3\n'
            "ImportError: cannot import name 'keyboard' from 'ursina'"
        )
        block = format_episodic_notes(
            query, mode="fix", workspace=str(tmp_path), embedder=HashEmbedder()
        )
        assert block.startswith("\n## SUCCESSFUL RUN EXAMPLES")
        assert "keyboard" in block
        clear_index_cache()


class TestRealCorpusIntegration:
    """Guarded against the live reports/traces corpus.

    Skipped unless AGENT_RAG_EPISODES is set, because it reads the real
    (large) trace directory.  Proves the feature works end-to-end on real
    data, not just synthetic traces.
    """

    def test_fix_retrieval_surfaces_import_error_episodes(self, monkeypatch):
        if not os.environ.get("AGENT_RAG_EPISODES"):
            pytest.skip("set AGENT_RAG_EPISODES=1 to run real-corpus integration")
        clear_episode_cache()
        clear_index_cache()
        eps = successful_episodes(".")
        assert eps, "expected at least some successful episodes in reports/traces"
        idx = EpisodeIndex(eps, embedder=HashEmbedder())
        out = idx.retrieve(
            "ImportError: cannot import name 'keyboard' from 'ursina'",
            mode="fix",
            k=3,
        )
        assert out, "fix retrieval must return episodes for a real ImportError query"
        assert all("ImportError" in ec for ec in (e.error_classes for e in out))
        # disabled flag must never alter the prompt contract
        monkeypatch.delenv("AGENT_RAG_EPISODES", raising=False)
        assert (
            format_episodic_notes(
                "ImportError in foo", mode="fix", workspace=".", embedder=HashEmbedder()
            )
            == ""
        )
        clear_index_cache()


class TestVerificationMetadata:
    """MemGuard-style verification metadata + failed-test admission gate."""

    def _graph(self, tmp_path, name, events):
        from harnessfix.htir import compile_trace

        p = _trace(tmp_path, name, events)
        return compile_trace(p)

    def test_episode_carries_verification_metadata(self, tmp_path):
        graph = self._graph(
            tmp_path,
            "v1.jsonl",
            _successful_events(
                "v1",
                "ImportError in foo",
                file="agent_core/foo.py",
                err="ImportError: cannot import name 'keyboard'",
            ),
        )
        ep = extract_episode(graph)
        assert ep is not None
        v = ep.meta["verification"]
        assert v["status"] == "unverified"
        assert 0.0 < v["confidence"] < 1.0
        assert v["uncertainty"]
        assert v["conflicts"] == []
        assert v["archival_state"] == "active"

    def test_failed_tests_never_admitted(self, tmp_path):
        events = [
            _begin("v2", "fix the failing tests in bar.py"),
            _tool(
                "v2",
                "run",
                {"command": "pytest"},
                result=(
                    "FAILED tests/test_x.py::test_y - AssertionError"
                    "\n=== 1 failed in 0.5s ==="
                ),
            ),
            _llm(
                "v2",
                (
                    "Fixed it; the failing test now passes with a full explanation"
                    " of the change and rationale for why it is correct now."
                ),
                n=3,
            ),
            _loop_end("v2", "completed"),
        ]
        graph = self._graph(tmp_path, "v2.jsonl", events)
        assert extract_episode(graph) is None
        assert successful_episodes(str(tmp_path)) == []

    def test_pass_signal_marks_verified(self, tmp_path):
        events = [
            _begin("v3", "ImportError in baz.py"),
            _tool(
                "v3",
                "run",
                {"command": "pytest"},
                result="=== 12 passed in 0.5s ===",
            ),
            _llm(
                "v3",
                (
                    "Fixed it; the failing test now passes with a full explanation"
                    " of the change and rationale for why it is correct now."
                ),
                n=3,
            ),
            _loop_end("v3", "completed"),
        ]
        graph = self._graph(tmp_path, "v3.jsonl", events)
        ep = extract_episode(graph)
        assert ep is not None
        v = ep.meta["verification"]
        assert v["status"] == "verified"
        assert v["confidence"] > 0.5

    def test_guard_with_answer_recorded_as_conflict(self, tmp_path):
        events = [
            _begin("v4", "task"),
            _tool("v4", "write", {"path": "c.py"}),
            _llm(
                "v4",
                (
                    "I delivered the final answer with a full explanation"
                    " of the fix and why it works correctly here."
                ),
                n=2,
            ),
            _loop_end("v4", "stuck"),
        ]
        graph = self._graph(tmp_path, "v4.jsonl", events)
        ep = extract_episode(graph)
        assert ep is not None
        v = ep.meta["verification"]
        assert any("stuck" in c for c in v["conflicts"])

    def test_completed_without_answer_recorded_as_conflict(self, tmp_path):
        events = [
            _begin("v5", "task"),
            _tool("v5", "write", {"path": "d.py"}),
            _loop_end("v5", "completed"),
        ]
        graph = self._graph(tmp_path, "v5.jsonl", events)
        ep = extract_episode(graph)
        assert ep is not None
        v = ep.meta["verification"]
        assert any("final answer" in c for c in v["conflicts"])

    def test_retrieve_filters_by_verification(self, tmp_path):
        ev_verified = [
            _begin("v6a", "ImportError in foo.py"),
            _tool(
                "v6a",
                "run",
                {"command": "pytest"},
                result="=== 12 passed in 0.5s ===",
            ),
            _llm(
                "v6a",
                (
                    "Fixed it; the failing test now passes with a full explanation"
                    " of the change and rationale for why it is correct now."
                ),
                n=3,
            ),
            _loop_end("v6a", "completed"),
        ]
        ev_unverified = _successful_events(
            "v6b", "ImportError in foo.py", file="agent_core/foo.py"
        )
        _trace(tmp_path, "v6a.jsonl", ev_verified)
        _trace(tmp_path, "v6b.jsonl", ev_unverified)
        eps = successful_episodes(str(tmp_path))
        assert len(eps) == 2
        idx = EpisodeIndex(eps, embedder=HashEmbedder())
        out_all = idx.retrieve("ImportError in foo.py", mode="implement", k=3)
        assert len(out_all) == 2
        out_verified = idx.retrieve(
            "ImportError in foo.py", mode="implement", k=3, verification="verified"
        )
        assert len(out_verified) == 1
        assert out_verified[0].task_id == "v6a"

    @pytest.mark.parametrize("bad", ["verified", None, ["verified"], 42])
    def test_retrieve_verification_filter_tolerates_malformed_meta(self, tmp_path, bad):
        """Malformed trust metadata must not crash the filter nor guess a status.

        Regression: the filter used ``meta.get("verification", {}).get("status")``
        which raises AttributeError when ``verification`` is a string / None /
        list / number - contradicting the module rule that malformed metadata
        falls back to the unverified tier, never to a guess of "trusted".
        """
        _trace(tmp_path, "v8a.jsonl", _verified_events("v8a", "ImportError in foo.py"))
        _trace(
            tmp_path,
            "v8b.jsonl",
            _successful_events(
                "v8b", "ImportError in foo.py", file="agent_core/foo.py"
            ),
        )
        eps = successful_episodes(str(tmp_path))
        assert len(eps) == 2
        by_task = {ep.task_id: ep for ep in eps}
        # Corrupt the unverified episode's trust metadata (meta is a plain
        # dict even though Episode is frozen).
        by_task["v8b"].meta["verification"] = bad
        idx = EpisodeIndex(eps, embedder=HashEmbedder())
        out_verified = idx.retrieve(
            "ImportError in foo.py", mode="implement", k=3, verification="verified"
        )
        assert [ep.task_id for ep in out_verified] == ["v8a"]
        # The malformed episode has NO status: it must not match "unverified"
        # either (excluded, never guessed).
        out_unverified = idx.retrieve(
            "ImportError in foo.py", mode="implement", k=3, verification="unverified"
        )
        assert out_unverified == []
        # Unfiltered retrieval still works and still ranks the malformed
        # episode at the unverified tier (no crash in _verification_confidence).
        out_all = idx.retrieve("ImportError in foo.py", mode="implement", k=3)
        assert len(out_all) == 2

    def test_format_notes_renders_verification_line(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENT_RAG_EPISODES", "1")
        clear_index_cache()
        _trace(
            tmp_path,
            "v7.jsonl",
            [
                _begin("v7", "ImportError in foo.py"),
                _tool(
                    "v7",
                    "run",
                    {"command": "pytest"},
                    result="=== 12 passed in 0.5s ===",
                ),
                _llm(
                    "v7",
                    (
                    "Fixed it; the failing test now passes with a full explanation"
                    " of the change and rationale for why it is correct now."
                ),
                    n=3,
                ),
                _loop_end("v7", "completed"),
            ],
        )
        block = format_episodic_notes(
            "ImportError in foo.py",
            mode="implement",
            workspace=str(tmp_path),
            embedder=HashEmbedder(),
        )
        assert "verification: verified" in block
        clear_index_cache()


class _ControlledEmbedder:
    """Exact-vector fake so cosine similarity is fully determined by the table.

    Legitimate injection point (EpisodeIndex takes ``embedder=``); it controls
    only the *similarity* input to ranking, never the trust metadata derivation
    (episodes are still built via the real trace -> episode path).
    """

    def __init__(self, vectors):  # dict text -> list[float]
        self._vectors = dict(vectors)
        self.dim = len(next(iter(vectors.values()))) if vectors else 4

    def from_string(self, text):
        import numpy as np

        vec = self._vectors.get(text)
        return np.array(vec if vec is not None else [0.0] * self.dim, dtype=np.float64)


def _verified_events(task, problem, file="agent_core/foo.py"):
    return [
        _begin(task, problem),
        _tool(task, "write", {"path": file}, result="Written"),
        _tool(
            task,
            "run",
            {"command": "pytest tests/test_foo.py -q"},
            result="=== 12 passed in 0.5s ===",
        ),
        _llm(
            task,
            (
                "Fixed it; the failing test now passes with a full explanation"
                " of the change and rationale for why it is correct now."
            ),
            n=3,
        ),
        _loop_end(task, "completed"),
    ]


class TestLimitationCircumventions:
    def test_render_shows_conflicts_line(self, tmp_path):
        events = [
            _begin("c1", "ImportError in foo.py"),
            _tool("c1", "write", {"path": "agent_core/foo.py"}, result="Written"),
            _llm(
                "c1",
                (
                    "Fixed it; the failing test now passes with a full explanation"
                    " of the change and rationale for why it is correct now."
                ),
                n=2,
            ),
            _loop_end("c1", "stuck"),
        ]
        graph = self._graph(tmp_path, "c1.jsonl", events)
        ep = extract_episode(graph)
        assert ep is not None
        rendered = ep.render()
        assert "conflicts:" in rendered
        assert "stuck" in rendered

    def test_render_shows_uncertainty_line(self, tmp_path):
        events = _successful_events(
            "c2",
            "ImportError in foo.py",
            file="agent_core/foo.py",
            err="ImportError: cannot import name 'keyboard'",
        )
        graph = self._graph(tmp_path, "c2.jsonl", events)
        ep = extract_episode(graph)
        assert ep is not None
        rendered = ep.render()
        assert "uncertainty:" in rendered
        assert "no verification signal" in rendered

    def _controlled_index(self, tmp_path, events_by_task):
        for task, events in events_by_task.items():
            _trace(tmp_path, f"{task}.jsonl", events)
        eps = successful_episodes(str(tmp_path))
        return eps

    def test_retrieve_verified_beats_unverified_at_comparable_similarity(
        self, tmp_path
    ):
        ev_v = _verified_events("r1v", "ImportError in foo.py")
        ev_u = _successful_events(
            "r2u",
            "ImportError in foo.py",
            file="agent_core/foo.py",
            err="ImportError: cannot import name 'keyboard'",
        )
        eps = self._controlled_index(tmp_path, {"r1v": ev_v, "r2u": ev_u})
        assert len(eps) == 2
        by_task = {ep.task_id: ep for ep in eps}
        # Query vector [1,0,0,0]; verified episode at raw sim 0.7 (lower than
        # unverified's 0.9) but with 3x the confidence -> must rank first.
        table = {
            by_task["r1v"].index_text: [0.7, 0.7141428428542856, 0.0, 0.0],
            by_task["r2u"].index_text: [0.9, 0.4358898943540673, 0.0, 0.0],
            "ImportError in foo.py": [1.0, 0.0, 0.0, 0.0],
        }
        idx = EpisodeIndex(eps, embedder=_ControlledEmbedder(table))
        out = idx.retrieve("ImportError in foo.py", mode="implement", k=3)
        assert [ep.task_id for ep in out] == ["r1v", "r2u"]

    def test_retrieve_preserves_similarity_order_when_confidence_equal(self, tmp_path):
        ev_a = _successful_events(
            "r3a",
            "ImportError in foo.py",
            file="agent_core/foo.py",
            err="ImportError: cannot import name 'keyboard'",
        )
        ev_b = _successful_events(
            "r3b",
            "ValueError in bar.py",
            file="agent_core/bar.py",
            err="ValueError: something happened with the value here",
        )
        eps = self._controlled_index(tmp_path, {"r3a": ev_a, "r3b": ev_b})
        assert len(eps) == 2
        by_task = {ep.task_id: ep for ep in eps}
        # Both unverified (same confidence) -> raw similarity order preserved.
        table = {
            by_task["r3a"].index_text: [0.9, 0.4358898943540673, 0.0, 0.0],
            by_task["r3b"].index_text: [0.7, 0.7141428428542856, 0.0, 0.0],
            "ImportError in foo.py": [1.0, 0.0, 0.0, 0.0],
        }
        idx = EpisodeIndex(eps, embedder=_ControlledEmbedder(table))
        out = idx.retrieve("ImportError in foo.py", mode="implement", k=3)
        assert [ep.task_id for ep in out] == ["r3a", "r3b"]

    def _graph(self, tmp_path, name, events):
        p = _trace(tmp_path, name, events)
        from harnessfix.htir import compile_trace

        return compile_trace(p)


def _call(task, tool, args, tc="tc1", n=1):
    """tool_call event mirroring the real trace shape (command in args_hash)."""
    return {
        "task_id": task,
        "ts": 3.0,
        "kind": "tool_call",
        "layer": "tool_interface",
        "iteration": n,
        "tool": tool,
        "tc_id": tc,
        "args_hash": json.dumps(args),
    }


def _res(task, args, result, tc="tc1"):
    """tool_result event: real traces carry the command in args_hash AND the
    harness-recorded [EXIT CODE: N] marker inside `result`."""
    return {
        "task_id": task,
        "ts": 3.5,
        "kind": "tool_result",
        "layer": "tool_interface",
        "tool": "run",
        "tc_id": tc,
        "args_hash": json.dumps(args),
        "result": result,
    }


class TestHarnessExitCodeAttestation:
    """The harness records each run-tool exit code as ``[EXIT CODE: N]`` in
    the tool_result payload (paired with a test command via tc_id).  That is
    ground truth about that command - not model prose - so it outranks the
    self-reported pytest-summary signal."""

    def _graph(self, tmp_path, name, events):
        from harnessfix.htir import compile_trace

        return compile_trace(_trace(tmp_path, name, events))

    _ANSWER = (
        "Fixed by adjusting imports; full explanation of the change and why "
        "the suite is green now included for completeness."
    )

    def test_attested_zero_exit_is_verified(self, tmp_path):
        from harnessfix.episodes import verification_metadata

        graph = self._graph(
            tmp_path,
            "e1.jsonl",
            [
                _begin("e1", "ImportError in foo.py"),
                _call("e1", "run", {"command": "python -m pytest tests/test_foo.py"}),
                _res(
                    "e1",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "4 passed in 0.5s\n[EXIT CODE: 0]",
                ),
                _llm("e1", self._ANSWER, n=3),
                _loop_end("e1", "completed"),
            ],
        )
        v = verification_metadata(graph)
        assert v["status"] == "verified"
        assert v["confidence"] >= 0.8
        assert "exit code" in v["uncertainty"].lower()

    def test_attested_nonzero_exit_never_admitted(self, tmp_path):
        from harnessfix.episodes import verification_metadata

        graph = self._graph(
            tmp_path,
            "e2.jsonl",
            [
                _begin("e2", "ImportError in foo.py"),
                _call("e2", "run", {"command": "python -m pytest tests/test_foo.py"}),
                _res(
                    "e2",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "[EXIT CODE: 1]",
                ),
                _llm("e2", self._ANSWER, n=3),
                _loop_end("e2", "completed"),
            ],
        )
        assert verification_metadata(graph)["status"] == "failed"
        assert extract_episode(graph) is None

    def test_unrelated_nonzero_exit_does_not_fail(self, tmp_path):
        graph = self._graph(
            tmp_path,
            "e3.jsonl",
            [
                _begin("e3", "ImportError in foo.py"),
                _call("e3", "run", {"command": "grep -r needle src/"}),
                _res("e3", {"command": "grep -r needle src/"}, "[EXIT CODE: 1]"),
                _llm("e3", self._ANSWER, n=3),
                _loop_end("e3", "completed"),
            ],
        )
        ep = extract_episode(graph)
        assert ep is not None
        assert ep.meta["verification"]["status"] == "unverified"

    def test_attested_zero_beats_stale_failed_prose(self, tmp_path):
        from harnessfix.episodes import verification_metadata

        graph = self._graph(
            tmp_path,
            "e4.jsonl",
            [
                _begin("e4", "ImportError in foo.py"),
                _tool(
                    "e4",
                    "run",
                    {"command": "python -m pytest tests/test_foo.py"},
                    result="FAILED tests/test_foo.py::test_a\n1 failed in 0.5s",
                ),
                _call("e4", "run", {"command": "python -m pytest tests/test_foo.py"}),
                _res(
                    "e4",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "1 passed in 0.5s\n[EXIT CODE: 0]",
                ),
                _llm("e4", self._ANSWER, n=3),
                _loop_end("e4", "completed"),
            ],
        )
        v = verification_metadata(graph)
        assert v["status"] == "verified"

    def test_prose_exit_marker_is_not_attestation(self, tmp_path):
        from harnessfix.episodes import verification_metadata

        graph = self._graph(
            tmp_path,
            "e5.jsonl",
            [
                _begin("e5", "ImportError in foo.py"),
                _llm(
                    "e5",
                    "Docs say: run the suite and check `[EXIT CODE: 0]` after pytest.",
                    n=2,
                ),
                _tool(
                    "e5",
                    "run",
                    {"command": "python -m pytest tests/"},
                    result="no marker here",
                ),
                _llm("e5", self._ANSWER, n=3),
                _loop_end("e5", "completed"),
            ],
        )
        v = verification_metadata(graph)
        assert v["status"] == "unverified"

    def test_multi_run_gate_last_code_decides(self, tmp_path):
        """Real fix traces run tests red first and green last; the gate the
        run ENDS on is what episodic memory should record."""
        from harnessfix.episodes import verification_metadata

        graph = self._graph(
            tmp_path,
            "e6.jsonl",
            [
                _begin("e6", "ImportError in foo.py"),
                _call(
                    "e6",
                    "run",
                    {"command": "python -m pytest tests/test_foo.py"},
                    tc="a",
                ),
                _res(
                    "e6",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "[EXIT CODE: 1]",
                    tc="a",
                ),
                _call(
                    "e6",
                    "run",
                    {"command": "python -m pytest tests/test_foo.py"},
                    tc="b",
                ),
                _res(
                    "e6",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "[EXIT CODE: 0]",
                    tc="b",
                ),
                _llm("e6", self._ANSWER, n=3),
                _loop_end("e6", "completed"),
            ],
        )
        v = verification_metadata(graph)
        assert v["status"] == "verified"

        # Ending on red: the same trace with the runs swapped is failed.
        graph = self._graph(
            tmp_path,
            "e7.jsonl",
            [
                _begin("e7", "ImportError in foo.py"),
                _call(
                    "e7",
                    "run",
                    {"command": "python -m pytest tests/test_foo.py"},
                    tc="a",
                ),
                _res(
                    "e7",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "[EXIT CODE: 0]",
                    tc="a",
                ),
                _call(
                    "e7",
                    "run",
                    {"command": "python -m pytest tests/test_foo.py"},
                    tc="b",
                ),
                _res(
                    "e7",
                    {"command": "python -m pytest tests/test_foo.py"},
                    "[EXIT CODE: 1]",
                    tc="b",
                ),
                _llm("e7", self._ANSWER, n=3),
                _loop_end("e7", "completed"),
            ],
        )
        assert verification_metadata(graph)["status"] == "failed"
        assert extract_episode(graph) is None
