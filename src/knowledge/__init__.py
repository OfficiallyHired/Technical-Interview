"""Curated skill ontology and deterministic inference over it.

The public surface is deliberately small. Callers get a `SkillGraph` and ask it
domain questions (`implied_by`, `specializations_of`, `associates_of`); they never
touch networkx, and they never see the on-disk pack models. See `graph.py` for the
edge-direction convention the whole engine rests on.
"""

from .graph import ImplicationPath, NodeId, SkillGraph
from .inference import (
    HeldSkill,
    HeldSkills,
    RequirementVerdict,
    SkillClaim,
    build_held_skills,
    classify_requirement,
)
from .loader import (
    MAX_IMPLICATION_CLOSURE,
    OntologyError,
    build_graph,
    load_ontology,
    load_ontology_files,
)
from .node_embeddings import (
    NodeEmbeddingError,
    build_node_vectors,
    cache_path,
    embedding_text,
    fingerprint,
)
from .normalization import normalize, variants
from .ontology_schema import EdgeKind, OntologyEdge, OntologyNode, OntologyPack
from .resolver import Resolution, Resolver

__all__ = [
    # Graph
    "ImplicationPath",
    "NodeId",
    "SkillGraph",
    # Inference
    "HeldSkill",
    "HeldSkills",
    "RequirementVerdict",
    "SkillClaim",
    "build_held_skills",
    "classify_requirement",
    # Loading
    "MAX_IMPLICATION_CLOSURE",
    "OntologyError",
    "build_graph",
    "load_ontology",
    "load_ontology_files",
    # Resolution
    "Resolution",
    "Resolver",
    # Node vectors
    "NodeEmbeddingError",
    "build_node_vectors",
    "cache_path",
    "embedding_text",
    "fingerprint",
    # Normalization (shared with the resolver)
    "normalize",
    "variants",
    # On-disk format -- exported for the authoring script and tests, not for scoring
    "EdgeKind",
    "OntologyEdge",
    "OntologyNode",
    "OntologyPack",
]
