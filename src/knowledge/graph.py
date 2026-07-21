from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Mapping

import networkx as nx

from core import EdgeKind, OntologyEdge, OntologyNode

NodeId = str


@dataclass(frozen=True, slots=True)
class ImplicationPath:
    target: NodeId
    hops: int
    path: tuple[NodeId, ...]
    kinds: tuple[EdgeKind, ...]

    @property
    def dominant_kind(self) -> EdgeKind:
        return (
            EdgeKind.PREREQ
            if all(kind is EdgeKind.PREREQ for kind in self.kinds)
            else EdgeKind.BROADER
        )


class SkillGraph:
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

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def node_ids(self) -> tuple[NodeId, ...]:
        return tuple(self._nodes)

    def node(self, node_id: NodeId) -> OntologyNode:
        return self._nodes[node_id]

    @property
    def edges(self) -> tuple[OntologyEdge, ...]:
        return self._edges

    @property
    def hard_view(self) -> nx.DiGraph:
        return self._hard

    def implied_by(
        self, node_id: NodeId, *, max_hops: int | None = None
    ) -> dict[NodeId, ImplicationPath]:
        if node_id not in self._hard:
            return {}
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

    def generalizations_of(self, node_id: NodeId) -> frozenset[NodeId]:
        if node_id not in self._hard:
            return frozenset()
        return frozenset(nx.descendants(self._hard, node_id))

    def specializations_of(self, node_id: NodeId) -> frozenset[NodeId]:
        if node_id not in self._hard:
            return frozenset()
        return frozenset(nx.ancestors(self._hard, node_id))

    def associates_of(self, node_id: NodeId) -> frozenset[NodeId]:
        if node_id not in self._soft:
            return frozenset()
        return frozenset(self._soft.successors(node_id)) | frozenset(
            self._soft.predecessors(node_id)
        )

    @cached_property
    def _reach_counts(self) -> dict[NodeId, int]:
        return {
            node_id: len(nx.ancestors(self._hard, node_id)) for node_id in self._nodes
        }

    def centrality(self, node_id: NodeId) -> float:
        if node_id not in self._nodes or len(self._nodes) <= 1:
            return 0.0
        return self._reach_counts[node_id] / (len(self._nodes) - 1)


__all__ = ["ImplicationPath", "NodeId", "SkillGraph"]
