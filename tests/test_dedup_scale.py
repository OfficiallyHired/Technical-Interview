from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from retrieval.dedup.config import DedupConfig
from retrieval.dedup.index import USearchSemanticIndex


def test_usearch_add_search_remove_save_and_load(tmp_path: Path) -> None:
    dimension = 32
    config = DedupConfig(model_name="synthetic", embedding_dimension=dimension)
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(100, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    keys = np.arange(1, 101, dtype=np.uint64)

    index = USearchSemanticIndex(config)
    index.add(keys.tolist(), vectors)
    found, distances = index.search(vectors[:3], 10)
    assert found.shape == distances.shape == (3, 10)
    assert [int(row[0]) for row in found] == [1, 2, 3]

    index.remove([1])
    assert index.size == 99
    path = tmp_path / "questions.usearch"
    index.save(path)

    loaded = USearchSemanticIndex(config, path=path)
    assert loaded.size == 99
    found_after_load, _ = loaded.search(vectors[:1], 10)
    assert 1 not in set(map(int, found_after_load[0]))


@pytest.mark.scale
@pytest.mark.skipif(
    os.environ.get("RUN_DEDUP_SCALE_TEST") != "1",
    reason="Set RUN_DEDUP_SCALE_TEST=1 to run the 100k-vector smoke test",
)
def test_persistent_index_handles_100k_vectors(tmp_path: Path) -> None:
    dimension = 32
    config = DedupConfig(
        model_name="synthetic",
        embedding_dimension=dimension,
    )
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(100_000, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = USearchSemanticIndex(config)
    index.add(np.arange(1, 100_001).tolist(), vectors)
    keys, _ = index.search(vectors[:10], 50)
    assert keys.shape == (10, 50)
    path = tmp_path / "questions.usearch"
    index.save(path)
    assert path.exists() and path.stat().st_size > 0
