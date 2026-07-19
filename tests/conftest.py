from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from core import Settings
from knowledge import SkillGraph, load_ontology_files

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TINY_ONTOLOGY = FIXTURES / "ontology.tiny.yaml"


class FakeEmbeddings:
    """Deterministic stand-in for an embedding backend. No network, no model.

    Unlisted texts get a hash-seeded random unit vector. In 64 dimensions those are
    near-orthogonal, so by default *nothing* is similar to anything -- which is the
    right baseline: a test that resolves through the embedding path has to say so
    explicitly, and every other test proves the lexical layer works unaided.

    Pass `overrides` to place specific texts at specific coordinates when a test needs
    a controlled cosine (e.g. to exercise the margin gate).
    """

    def __init__(
        self,
        overrides: dict[str, list[float]] | None = None,
        dim: int = 64,
    ) -> None:
        self._overrides = overrides or {}
        self._dim = dim
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([self._vector(text) for text in texts], dtype=np.float64)

    def _vector(self, text: str) -> np.ndarray:
        if text in self._overrides:
            raw = np.zeros(self._dim, dtype=np.float64)
            supplied = np.asarray(self._overrides[text], dtype=np.float64)
            raw[: len(supplied)] = supplied
        else:
            seed = int.from_bytes(
                hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"
            )
            raw = np.random.default_rng(seed).normal(size=self._dim)

        norm = float(np.linalg.norm(raw))
        # core.embeddings L2-normalizes on write, so downstream dot products are
        # cosines. The fake must honour that or the resolver's maths is meaningless.
        return raw / norm if norm else raw


@pytest.fixture(scope="session")
def tiny_graph() -> SkillGraph:
    """The 20-node test ontology. Session-scoped -- SkillGraph is immutable."""
    return load_ontology_files((TINY_ONTOLOGY,))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with the resolver knobs pinned and the vector cache redirected.

    Built explicitly rather than through `get_settings()` so a developer's .env cannot
    change what the tests assert, and so no test ever writes into the repo tree.
    """
    return Settings(
        node_embedding_cache_dir=tmp_path / "embeddings",
        enable_embedding_resolution=True,
        resolver_accept_threshold=0.62,
        resolver_margin=0.04,
        resolver_cross_category_penalty=0.05,
    )
