"""Traversal over a loaded skill ontology.

EDGE DIRECTION -- the convention the whole engine rests on
==========================================================

Edges point from the SPECIFIC/DEPENDENT node toward the GENERAL/PREREQUISITE node::

    pytorch --prereq--> python          "PyTorch requires Python"
    pytorch --broader--> deep_learning  "PyTorch is a deep learning framework"

So, following hard edges *forward* from a node yields everything holding that node
implies. `implied_by("pytorch")` -> {python, deep_learning, machine_learning, ...}.
Following them *backward* yields everything that would satisfy a requirement for that
node. `specializations_of("data_analysis")` -> {pandas, numpy, ...}.

The asymmetry this buys is the entire point of the module, and it cuts one way only:

    holding a DESCENDANT satisfies a requirement -- Pandas satisfies "data analysis"
    holding an ANCESTOR does NOT               -- "machine learning" does not satisfy
                                                  "reinforcement learning"

This is the single highest-risk convention in the codebase: `ancestors` and
`descendants` are trivially easy to invert, and an inversion produces a graph that
still loads, still scores, and is wrong everywhere. It is confined here on purpose.
No caller outside this module should ever type the word "ancestors" -- callers use
`implied_by` / `specializations_of` / `associates_of`, which say what they mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Mapping

import networkx as nx

from knowledge.ontology_schema import EdgeKind, OntologyEdge, OntologyNode

NodeId = str


@dataclass(frozen=True, slots=True)
class ImplicationPath:
    """How a node came to be implied, for provenance on the API response."""

    target: NodeId
    hops: int
    path: tuple[NodeId, ...]  # source -> ... -> target, inclusive at both ends
    kinds: tuple[EdgeKind, ...]  # parallel to the steps in `path`

    @property
    def dominant_kind(self) -> EdgeKind:
        """PREREQ only when the whole chain is prereq; otherwise BROADER.

        A chain mixing "is a kind of" with "requires" is a weaker claim than a pure
        prerequisite chain, and the scorer treats it as such.
        """
        return (
            EdgeKind.PREREQ
            if all(kind is EdgeKind.PREREQ for kind in self.kinds)
            else EdgeKind.BROADER
        )


class SkillGraph:
    """Immutable view over a merged ontology. Pure: no I/O, no settings, no embeddings.

    Two edge-filtered subgraphs are built once at construction:

    - `_hard`  -- prereq + broader. Closed over transitively.
    - `_soft`  -- enhances + co_occurs. Traversed one hop, NEVER closed over.
    """

    def __init__(
        self,
        nodes: Mapping[NodeId, OntologyNode],
        edges: tuple[OntologyEdge, ...],
    ) -> None:
        self._nodes = dict(nodes)
        self._edges = edges

        hard: nx.DiGraph = nx.DiGraph()
        soft: nx.DiGraph = nx.DiGraph()
        hard.add_nodes_from(self._nodes)
        soft.add_nodes_from(self._nodes)
        for edge in edges:
            target = hard if edge.kind.is_hard else soft
            target.add_edge(edge.from_id, edge.to_id, kind=edge.kind)

        self._hard = nx.freeze(hard)
        self._soft = nx.freeze(soft)

    # -- introspection ------------------------------------------------------

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def node_ids(self) -> tuple[NodeId, ...]:
        """Stable insertion order. The node-embedding cache is aligned to this."""
        return tuple(self._nodes)

    def node(self, node_id: NodeId) -> OntologyNode:
        return self._nodes[node_id]

    @property
    def edges(self) -> tuple[OntologyEdge, ...]:
        return self._edges

    @property
    def hard_view(self) -> nx.DiGraph:
        """Frozen prereq+broader subgraph. For integrity checks in `loader.py` only."""
        return self._hard

    # -- traversal ----------------------------------------------------------

    def implied_by(
        self, node_id: NodeId, *, max_hops: int | None = None
    ) -> dict[NodeId, ImplicationPath]:
        """Everything holding `node_id` implies, with the shortest path to each.

        Forward closure over hard edges. Excludes `node_id` itself -- an explicit
        skill is not "inferred", and the scorer treats those two cases differently.
        """
        if node_id not in self._hard:
            return {}

        # BFS rather than nx.descendants: we need the path and hop count for
        # provenance, not just set membership.
        found: dict[NodeId, ImplicationPath] = {}
        frontier: list[tuple[NodeId, tuple[NodeId, ...], tuple[EdgeKind, ...]]] = [
            (node_id, (node_id,), ())
        ]
        depth = 0
        while frontier and (max_hops is None or depth < max_hops):
            depth += 1
            next_frontier = []
            for current, path, kinds in frontier:
                for successor in self._hard.successors(current):
                    if successor == node_id or successor in found:
                        continue
                    step = self._hard.edges[current, successor]["kind"]
                    reached = ImplicationPath(
                        target=successor,
                        hops=depth,
                        path=(*path, successor),
                        kinds=(*kinds, step),
                    )
                    found[successor] = reached
                    next_frontier.append((successor, reached.path, reached.kinds))
            frontier = next_frontier
        return found

    def specializations_of(self, node_id: NodeId) -> frozenset[NodeId]:
        """Everything that would satisfy a requirement for `node_id`.

        Backward closure over hard edges: Pandas and NumPy specialize "data analysis",
        so holding either satisfies a requirement for it. Excludes `node_id` itself.
        """
        if node_id not in self._hard:
            return frozenset()
        return frozenset(nx.ancestors(self._hard, node_id))

    def generalizations_of(self, node_id: NodeId) -> frozenset[NodeId]:
        """Everything `node_id` implies, as a bare set.

        Same direction as `implied_by` without the path bookkeeping. Holding one of
        these does NOT satisfy a requirement for `node_id` -- it is the weaker,
        PARTIAL-worthy signal of having the parent concept but not the specific skill.
        """
        if node_id not in self._hard:
            return frozenset()
        return frozenset(nx.descendants(self._hard, node_id))

    def associates_of(self, node_id: NodeId) -> frozenset[NodeId]:
        """Adjacent skills, ONE HOP, in both directions. Never closed over.

        Docker and Kubernetes are associates: holding one is worth an interview
        question about the other, and nothing stronger. Association is not transitive,
        which is why this deliberately does not recurse.
        """
        if node_id not in self._soft:
            return frozenset()
        return frozenset(self._soft.successors(node_id)) | frozenset(
            self._soft.predecessors(node_id)
        )

    # -- ranking ------------------------------------------------------------

    @cached_property
    def _reach_counts(self) -> dict[NodeId, int]:
        return {
            node_id: len(nx.ancestors(self._hard, node_id)) for node_id in self._nodes
        }

    def centrality(self, node_id: NodeId) -> float:
        """How foundational a node is, in [0, 1].

        The share of the graph that depends on it: Python scores high, a niche
        fine-tuning technique scores near zero. Used to order interview topics so the
        scarce interview minutes go to the gaps that block the most.
        """
        if node_id not in self._nodes or len(self._nodes) <= 1:
            return 0.0
        return self._reach_counts[node_id] / (len(self._nodes) - 1)


__all__ = ["ImplicationPath", "NodeId", "SkillGraph"]
