"""Characterization tests for agent_core.orchestration.dependency_graph.

Covers TaskNode validation/serialization, DependencyGraph construction and
queries (nodes, edges, metadata), analysis (topological order, cycle
detection, transitive closure, critical path, roots/leaves), serialization
round-trips, and the build_graph_from_pairs / merge_graphs helpers.
"""

from __future__ import annotations

import pytest

from agent_core.orchestration.dependency_graph import (
    CycleError,
    DependencyGraph,
    DependencyGraphError,
    TaskNode,
    UnknownNodeError,
    build_graph_from_pairs,
    merge_graphs,
)


# ---------------------------------------------------------------------------
# TaskNode
# ---------------------------------------------------------------------------
class TestTaskNode:
    def test_empty_node_id_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            TaskNode("")

    def test_defaults(self):
        node = TaskNode("t1")
        assert node.task_type is None
        assert node.priority == 0
        assert node.metadata == {}

    def test_to_dict_round_trip(self):
        node = TaskNode("t1", task_type="build", priority=5, metadata={"k": "v"})
        data = node.to_dict()
        restored = TaskNode.from_dict(data)
        assert restored.node_id == "t1"
        assert restored.task_type == "build"
        assert restored.priority == 5
        assert restored.metadata == {"k": "v"}

    def test_from_dict_priority_as_string(self):
        node = TaskNode.from_dict({"node_id": "x", "priority": "3"})
        assert node.priority == 3


# ---------------------------------------------------------------------------
# DependencyGraph — construction and queries
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_add_node_returns_task_node(self):
        g = DependencyGraph()
        node = g.add_node("a", task_type="build")
        assert isinstance(node, TaskNode)
        assert g.has_node("a")

    def test_duplicate_node_raises(self):
        g = DependencyGraph()
        g.add_node("a")
        with pytest.raises(DependencyGraphError, match="already exists"):
            g.add_node("a")

    def test_add_edge_unknown_node_raises(self):
        g = DependencyGraph()
        g.add_node("a")
        with pytest.raises(UnknownNodeError):
            g.add_edge("a", "ghost")

    def test_self_loop_rejected(self):
        g = DependencyGraph()
        g.add_node("a")
        with pytest.raises(DependencyGraphError, match="Self-loops"):
            g.add_edge("a", "a")

    def test_add_dependency_alias_direction(self):
        g = DependencyGraph()
        g.add_node("dep")
        g.add_node("dependent")
        # add_dependency(dependent, dependency) -> edge dependency -> dependent
        g.add_dependency("dependent", "dep")
        assert g.neighbors("dep") == ["dependent"]
        assert g.predecessors("dependent") == ["dep"]

    def test_counts(self):
        g = DependencyGraph()
        g.add_node("a")
        g.add_node("b")
        g.add_edge("a", "b")
        assert g.node_count() == 2
        assert g.edge_count() == 1


class TestQueries:
    def test_get_node_unknown_raises(self):
        g = DependencyGraph()
        with pytest.raises(UnknownNodeError, match="ghost"):
            g.get_node("ghost")

    def test_neighbors_predecessors_unknown_raise(self):
        g = DependencyGraph()
        with pytest.raises(UnknownNodeError):
            g.neighbors("x")
        with pytest.raises(UnknownNodeError):
            g.predecessors("x")


class TestMetadata:
    def test_set_and_get_metadata(self):
        g = DependencyGraph()
        g.add_node("a")
        g.set_metadata("a", "owner", "alice")
        assert g.get_metadata("a", "owner") == "alice"

    def test_get_missing_key_returns_none(self):
        g = DependencyGraph()
        g.add_node("a")
        assert g.get_metadata("a", "nope") is None

    def test_set_metadata_unknown_node_raises(self):
        g = DependencyGraph()
        with pytest.raises(UnknownNodeError):
            g.set_metadata("ghost", "k", 1)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
class TestAnalysis:
    def _chain(self) -> DependencyGraph:
        """a -> b -> c chain."""
        g = DependencyGraph()
        for n in ("a", "b", "c"):
            g.add_node(n)
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        return g

    def test_topological_order_respects_edges(self):
        order = self._chain().topological_order()
        assert order.index("a") < order.index("b") < order.index("c")

    def test_find_cycle_empty_when_acyclic(self):
        assert self._chain().find_cycle() == []

    def test_validate_acyclic_true(self):
        assert self._chain().validate_acyclic() is True

    def test_cycle_detection_raises(self):
        g = DependencyGraph()
        for n in ("a", "b"):
            g.add_node(n)
        g.add_edge("a", "b")
        g.add_edge("b", "a")
        assert g.find_cycle() != []
        with pytest.raises(CycleError):
            g.topological_order()

    def test_transitive_closure_includes_self(self):
        closure = self._chain().transitive_closure("a")
        assert closure == {"a", "b", "c"}

    def test_descendants_exclude_self(self):
        desc = self._chain().descendants("a")
        assert desc == {"b", "c"}

    def test_ancestors(self):
        anc = self._chain().ancestors("c")
        assert anc == {"a", "b"}

    def test_roots_and_leaves(self):
        g = self._chain()
        assert g.roots() == ["a"]
        assert g.leaves() == ["c"]

    def test_critical_path_full_chain(self):
        path = self._chain().critical_path()
        assert path == ["a", "b", "c"]

    def test_unknown_node_in_analysis_raises(self):
        g = DependencyGraph()
        with pytest.raises(UnknownNodeError):
            g.transitive_closure("ghost")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
class TestSerialization:
    def test_to_dict_structure(self):
        g = self._sample()
        data = g.to_dict()
        assert data["name"] == "sample"
        assert len(data["nodes"]) == 3
        assert len(data["edges"]) == 2

    def test_json_round_trip(self):
        original = self._sample()
        restored = DependencyGraph.from_json(original.to_json())
        assert sorted(restored.all_nodes()) == sorted(original.all_nodes())
        assert restored.edge_count() == original.edge_count()
        assert restored.get_node("b").priority == 7

    def _sample(self) -> DependencyGraph:
        g = DependencyGraph(name="sample")
        g.add_node("a", priority=1)
        g.add_node("b", priority=7, metadata={"role": "build"})
        g.add_node("c")
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        return g


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class TestHelpers:
    def test_build_graph_from_pairs_auto_creates_nodes(self):
        g = build_graph_from_pairs([("dep", "source")])
        assert sorted(g.all_nodes()) == ["dep", "source"]
        assert g.neighbors("source") == ["dep"]

    def test_build_graph_ignores_self_loops_and_duplicates(self):
        g = build_graph_from_pairs(
            [("a", "a"), ("b", "a"), ("b", "a")]
        )
        assert g.edge_count() == 1

    def test_merge_graphs_combines(self):
        g1 = build_graph_from_pairs([("x", "w")])
        g2 = build_graph_from_pairs([("y", "z")])
        merged = merge_graphs(g1, g2)
        assert sorted(merged.all_nodes()) == ["w", "x", "y", "z"]

    def test_merge_graphs_rejects_duplicate_node_ids(self):
        g1 = build_graph_from_pairs([("x", "w")])
        g2 = build_graph_from_pairs([("x", "v")])
        with pytest.raises(DependencyGraphError, match="Duplicate node"):
            merge_graphs(g1, g2)

    def test_merge_graphs_rejects_cyclic_input(self):
        g = DependencyGraph()
        g.add_node("a")
        g.add_node("b")
        g.add_edge("a", "b")
        g.add_edge("b", "a")
        with pytest.raises(CycleError):
            merge_graphs(g)
