"""Precomputed vectors for ontology nodes, cached to disk.

One vector per node, row-aligned to `SkillGraph.node_ids`. The resolver dots a query
vector against this matrix, so a misalignment between rows and node ids does not raise
-- it silently resolves every term to the wrong node. That failure is the reason this
module is as paranoid as it is:

- the cache filename carries both the embedding model and a hash of the ontology, so a
  stale file cannot be picked up by accident -- no exact match means rebuild;
- the stored id array is compared against the graph's ids on load, and a mismatch is a
  hard error rather than a silent realignment;
- the file is never committed (see .gitignore). A committed cache that quietly
  disagrees with the configured model is far worse than a few seconds of rebuild.

Embedding text is "{label}: {definition}". Aliases are deliberately excluded: five of
them drag the centroid toward whichever surface form is most verbose, and matching
aliases is the lexical layer's job, which does it exactly rather than approximately.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from core import EmbeddingBackend, Settings, get_settings
from knowledge.graph import SkillGraph
from logs.logger import get_logger

logger = get_logger("ontology")

_UNSAFE_IN_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


class NodeEmbeddingError(Exception):
    """The vector cache does not match the ontology it claims to describe."""


def embedding_text(graph: SkillGraph, node_id: str) -> str:
    node = graph.node(node_id)
    return f"{node.label}: {node.definition}"


def fingerprint(graph: SkillGraph) -> str:
    """Hash of exactly what gets embedded, in row order.

    Keyed on the embedding texts rather than the whole YAML so that edits which cannot
    affect the vectors -- adding an edge, fixing a `note` typo -- do not force a
    needless rebuild, while any change to a label or definition does.
    """
    digest = hashlib.sha256()
    for node_id in graph.node_ids:
        digest.update(node_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(embedding_text(graph, node_id).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def cache_path(graph: SkillGraph, settings: Settings) -> Path:
    model_slug = _UNSAFE_IN_FILENAME.sub("-", settings.embedding_model).strip("-")
    return (
        settings.node_embedding_cache_dir
        / f"nodes.{model_slug}.{fingerprint(graph)[:12]}.npz"
    )


def _load_cached(path: Path, graph: SkillGraph) -> np.ndarray | None:
    if not path.exists():
        return None

    try:
        with np.load(path, allow_pickle=False) as payload:
            ids = [str(node_id) for node_id in payload["ids"]]
            vectors = np.asarray(payload["vectors"], dtype=np.float64)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("node vector cache %s unreadable (%s); rebuilding", path, exc)
        return None

    # The filename hash makes this near-impossible, which is exactly why a failure
    # here means something is wrong that we do not understand -- do not paper over it.
    if tuple(ids) != graph.node_ids:
        msg = (
            f"node vector cache {path} lists {len(ids)} ids that do not match the "
            f"loaded ontology's {len(graph)}; refusing to use it, since a row "
            f"misalignment resolves every skill to the wrong node without erroring"
        )
        raise NodeEmbeddingError(msg)

    if vectors.shape[0] != len(graph):
        msg = f"node vector cache {path} has {vectors.shape[0]} rows for {len(graph)} nodes"
        raise NodeEmbeddingError(msg)

    logger.info("node vectors loaded from cache: %s", path.name)
    return vectors


def build_node_vectors(
    graph: SkillGraph,
    embeddings: EmbeddingBackend,
    settings: Settings | None = None,
    *,
    refresh: bool = False,
) -> np.ndarray:
    """Return the (n_nodes, dim) matrix, row-aligned to `graph.node_ids`.

    Reads the disk cache when it matches; otherwise embeds every node in one batched
    call and writes it back.
    """
    settings = settings or get_settings()
    path = cache_path(graph, settings)

    if not refresh:
        cached = _load_cached(path, graph)
        if cached is not None:
            return cached

    texts = [embedding_text(graph, node_id) for node_id in graph.node_ids]
    logger.info("embedding %d ontology nodes (cache miss: %s)", len(texts), path.name)
    vectors = np.asarray(embeddings.embed_texts(texts), dtype=np.float64)

    if vectors.shape[0] != len(graph):
        msg = (
            f"embedding backend returned {vectors.shape[0]} vectors for "
            f"{len(graph)} nodes"
        )
        raise NodeEmbeddingError(msg)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Unicode dtype, not object -- object arrays need pickle to reload, and _load_cached
    # passes allow_pickle=False so an untrusted cache file cannot execute anything.
    np.savez_compressed(path, ids=np.array(graph.node_ids), vectors=vectors)
    logger.info("node vectors written to %s", path)
    return vectors


__all__ = [
    "NodeEmbeddingError",
    "build_node_vectors",
    "cache_path",
    "embedding_text",
    "fingerprint",
]
