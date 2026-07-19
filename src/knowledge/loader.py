"""Load ontology packs from YAML into a validated, frozen SkillGraph.

Per-record shape is `ontology_schema.py`'s job. This module owns the invariants that
only become checkable once every pack is merged -- acyclicity, alias uniqueness across
packs, closure caps -- and every one of them is a hard error. A malformed ontology
must fail at load, loudly, rather than silently mis-scoring candidates: these are
exactly the faults that produce a graph which still loads, still scores, and is wrong.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import networkx as nx
import yaml

from knowledge.graph import NodeId, SkillGraph
from knowledge.normalization import variants
from knowledge.ontology_schema import EdgeKind, OntologyEdge, OntologyNode, OntologyPack
from logs.logger import get_logger

logger = get_logger("ontology")

# Ships inside the package (see the hatchling `packages` list), so __file__-relative
# resolution works identically from an editable install and from a built wheel.
_DATA_DIR = Path(__file__).resolve().parent / "data"

# A node implying more than this many others is nearly always one careless edge to a
# near-universal root ("software engineering", "computer science") rather than a
# genuinely deep prerequisite chain. The failure mode is quiet -- scores drift upward
# across the board with nothing in the logs -- so it is caught structurally instead.
MAX_IMPLICATION_CLOSURE = 15


class OntologyError(Exception):
    """The ontology on disk is malformed. Never raised for a merely unknown skill."""


def _pack_path(pack: str) -> Path:
    return _DATA_DIR / f"ontology.{pack}.yaml"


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
    except Exception as exc:  # pydantic ValidationError, re-raised with the filename
        msg = f"ontology pack {path} failed validation: {exc}"
        raise OntologyError(msg) from exc


def build_graph(packs: tuple[OntologyPack, ...]) -> SkillGraph:
    """Merge validated packs and enforce every whole-graph invariant."""
    nodes: dict[NodeId, OntologyNode] = {}
    origin: dict[NodeId, str] = {}
    for pack in packs:
        for node in pack.nodes:
            if node.id in nodes:  # check 2: ids unique across packs
                msg = (
                    f"duplicate node id {node.id!r}: defined in pack "
                    f"{origin[node.id]!r} and again in {pack.pack!r}"
                )
                raise OntologyError(msg)
            nodes[node.id] = node
            origin[node.id] = pack.pack

    edges = tuple(edge for pack in packs for edge in pack.edges)

    _check_edge_endpoints(nodes, edges)  # check 5
    _check_surface_uniqueness(nodes)  # checks 3 and 4

    graph = SkillGraph(nodes, edges)

    _check_acyclic(graph)  # check 6
    _check_closure_bounded(graph)  # check 7
    _warn_on_suspicious_shape(graph)  # check 8, advisory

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
    """No normalized surface form may claim two nodes.

    This is the check that makes lexical resolution deterministic. A collision means
    the resolver's answer depends on dict ordering -- the single easiest way to poison
    the whole system, and invisible from the outside once it happens.
    """
    claims: dict[str, set[NodeId]] = defaultdict(set)
    for node in nodes.values():
        for surface in (node.label, *node.aliases):
            for variant in variants(surface):
                claims[variant].add(node.id)

    collisions = {
        variant: sorted(owners)
        for variant, owners in claims.items()
        if len(owners) > 1
    }
    if collisions:
        detail = "\n  ".join(
            f"{variant!r} claimed by {owners}" for variant, owners in sorted(collisions.items())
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
    """Advisory only -- shapes that are usually, but not always, authoring mistakes."""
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
    """Load, validate and cache the shipped ontology. Same pattern as get_settings()."""
    return build_graph(tuple(_read_pack(_pack_path(pack)) for pack in packs))


def load_ontology_files(paths: tuple[Path, ...]) -> SkillGraph:
    """Load packs from explicit paths. For tests and the authoring script."""
    return build_graph(tuple(_read_pack(path) for path in paths))


__all__ = [
    "MAX_IMPLICATION_CLOSURE",
    "OntologyError",
    "build_graph",
    "load_ontology",
    "load_ontology_files",
]
