from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import networkx as nx
import yaml

from core import EdgeKind, NodeId, OntologyEdge, OntologyNode, OntologyPack
from core.schemas.constants import (
    MAX_IMPLICATION_CLOSURE,
    ONTOLOGY_DATA_DIR,
)
from knowledge.graph import SkillGraph
from knowledge.normalization import variants
from logs.logger import get_logger

logger = get_logger("ontology_loader")


class OntologyError(Exception):
    pass


def _pack_path(pack: str) -> Path:
    return ONTOLOGY_DATA_DIR / f"ontology.{pack}.yaml"


def _read_pack(path: Path) -> OntologyPack:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        msg = f"ontology pack not found: {path}"
        raise OntologyError(msg) from exc
    except yaml.YAMLError as exc:
        msg = f"ontology pack {path} is not valid YAML: {exc}"
        raise OntologyError(msg) from exc
    if not isinstance(raw, dict):
        msg = f"ontology pack {path} must be a mapping at the top level"
        raise OntologyError(msg)
    try:
        return OntologyPack.model_validate(raw)
    except Exception as exc:
        msg = f"ontology pack {path} failed validation: {exc}"
        raise OntologyError(msg) from exc


def build_graph(packs: tuple[OntologyPack, ...]) -> SkillGraph:
    nodes: dict[NodeId, OntologyNode] = {}
    origin: dict[NodeId, str] = {}
    for pack in packs:
        for node in pack.nodes:
            if node.id in nodes:
                msg = (
                    f"duplicate node id {node.id!r}: defined in pack "
                    f"{origin[node.id]!r} and again in {pack.pack!r}"
                )
                raise OntologyError(msg)
            nodes[node.id] = node
            origin[node.id] = pack.pack
    edges = tuple(edge for pack in packs for edge in pack.edges)
    _check_edge_endpoints(nodes, edges)
    _check_surface_uniqueness(nodes)
    graph = SkillGraph(nodes, edges)
    _check_acyclic(graph)
    _check_closure_bounded(graph)
    _warn_on_suspicious_shape(graph)
    logger.info(
        "ontology loaded: packs=%s nodes=%d edges=%d",
        [pack.pack for pack in packs],
        len(nodes),
        len(edges),
    )
    return graph


def _check_edge_endpoints(
    nodes: dict[NodeId, OntologyNode], edges: tuple[OntologyEdge, ...]
) -> None:
    dangling = [
        f"{edge.from_id} --{edge.kind.value}--> {edge.to_id}"
        for edge in edges
        if edge.from_id not in nodes or edge.to_id not in nodes
    ]
    if dangling:
        msg = "edges reference undefined nodes:\n  " + "\n  ".join(dangling)
        raise OntologyError(msg)


def _check_surface_uniqueness(nodes: dict[NodeId, OntologyNode]) -> None:
    claims: dict[str, set[NodeId]] = defaultdict(set)
    for node in nodes.values():
        for surface in (node.label, *node.aliases):
            for variant in variants(surface):
                claims[variant].add(node.id)
    collisions = {
        variant: sorted(owners) for variant, owners in claims.items() if len(owners) > 1
    }
    if collisions:
        detail = "\n  ".join(
            f"{variant!r} claimed by {owners}"
            for variant, owners in sorted(collisions.items())
        )
        msg = f"surface forms claimed by more than one node:\n  {detail}"
        raise OntologyError(msg)


def _check_acyclic(graph: SkillGraph) -> None:
    hard = graph.hard_view
    if nx.is_directed_acyclic_graph(hard):
        return
    cycles = list(nx.simple_cycles(hard))[:5]
    rendered = "\n  ".join(" -> ".join([*cycle, cycle[0]]) for cycle in cycles)
    msg = (
        "prereq/broader edges must form a DAG; transitive closure over a cycle "
        f"never terminates meaningfully. Cycles found:\n  {rendered}"
    )
    raise OntologyError(msg)


def _check_closure_bounded(graph: SkillGraph) -> None:
    oversized = {
        node_id: len(implied)
        for node_id in graph.node_ids
        if len(implied := graph.implied_by(node_id)) > MAX_IMPLICATION_CLOSURE
    }
    if oversized:
        detail = "\n  ".join(
            f"{node_id} implies {count} nodes"
            for node_id, count in sorted(oversized.items(), key=lambda kv: -kv[1])
        )
        msg = (
            f"implication closure exceeds {MAX_IMPLICATION_CLOSURE} for some nodes, "
            "which almost always means an edge points at a near-universal root:\n  "
            f"{detail}"
        )
        raise OntologyError(msg)


def _warn_on_suspicious_shape(graph: SkillGraph) -> None:
    broader_parents: dict[NodeId, int] = defaultdict(int)
    for edge in graph.edges:
        if edge.kind is EdgeKind.BROADER:
            broader_parents[edge.from_id] += 1
    for node_id, count in broader_parents.items():
        if count > 3:
            logger.warning(
                "node %r has %d broader parents; poly-hierarchy inflates closure",
                node_id,
                count,
            )
    orphans = [
        node_id
        for node_id in graph.node_ids
        if not graph.implied_by(node_id)
        and not graph.specializations_of(node_id)
        and not graph.associates_of(node_id)
    ]
    if orphans:
        logger.warning(
            "%d nodes have no edges at all and can only ever match explicitly: %s",
            len(orphans),
            sorted(orphans)[:20],
        )


@lru_cache(maxsize=1)
def load_ontology(packs: tuple[str, ...] = ("core", "mldl")) -> SkillGraph:
    return build_graph(tuple(_read_pack(_pack_path(pack)) for pack in packs))


def load_ontology_files(paths: tuple[Path, ...]) -> SkillGraph:
    return build_graph(tuple(_read_pack(path) for path in paths))


__all__ = [
    "MAX_IMPLICATION_CLOSURE",
    "OntologyError",
    "build_graph",
    "load_ontology",
    "load_ontology_files",
]
