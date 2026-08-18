from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from core import EmbeddingBackend, Settings, get_settings
from core.schemas.constants import UNSAFE_IN_FILENAME_PATTERN
from knowledge.graph import SkillGraph
from logs.logger import get_logger

logger = get_logger("ontology_node_embeddings")


class NodeEmbeddingError(Exception):
    pass


def embedding_text(graph: SkillGraph, node_id: str) -> str:
    node = graph.node(node_id)
    return f"{node.label}: {node.definition}"


def fingerprint(graph: SkillGraph) -> str:
    digest = hashlib.sha256()
    for node_id in graph.node_ids:
        digest.update(node_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(embedding_text(graph, node_id).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def cache_path(graph: SkillGraph, settings: Settings, model: str | None = None) -> Path:
    """Path for this graph's node vectors under `model`.

    `model` defaults to the configured one but must be the model that actually produced
    the vectors whenever a fallback can intervene: the hosted and local models return
    different dimensions, and the id/row guards below both pass on a mismatched cache,
    so keying by the setting alone would let one model's vectors load as the other's.
    """
    model_slug = UNSAFE_IN_FILENAME_PATTERN.sub(
        "-", model or settings.embedding_model
    ).strip("-")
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
    settings = settings or get_settings()
    model = getattr(embeddings, "active_model", None) or settings.embedding_model
    path = cache_path(graph, settings, model)
    if not refresh:
        cached = _load_cached(path, graph)
        if cached is not None:
            return cached
    texts = [embedding_text(graph, node_id) for node_id in graph.node_ids]
    logger.info("embedding %d ontology nodes (cache miss: %s)", len(texts), path.name)
    vectors = np.asarray(embeddings.embed_texts(texts), dtype=np.float64)
    # Re-read the model: a fallback may have switched backends during that call, and
    # writing the standby's vectors under the primary's slug is exactly the corruption
    # this keying exists to prevent.
    produced_by = getattr(embeddings, "active_model", None) or model
    if produced_by != model:
        path = cache_path(graph, settings, produced_by)
    if vectors.shape[0] != len(graph):
        msg = (
            f"embedding backend returned {vectors.shape[0]} vectors for "
            f"{len(graph)} nodes"
        )
        raise NodeEmbeddingError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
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
