from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from retrieval.config import RetrievalSettings
from retrieval.embeddings import LocalEmbeddingProvider
from retrieval.exceptions import EmbeddingError
from retrieval.model_specs import get_model_spec, model_specs_fingerprint


class FakeTokenizer:
    def __call__(self, texts, **_kwargs):
        return {
            "input_ids": [list(range(len(text.split()) + 2)) for text in texts],
            "length": [len(text.split()) + 2 for text in texts],
        }


class FakeModel:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 0
        self.seen: list[str] = []
        self.evaluation_mode = False

    def eval(self):
        self.evaluation_mode = True
        return self

    def encode(self, sentences, **_kwargs):
        self.seen.extend(sentences)
        values = np.ones((len(sentences), self.dimension), dtype=np.float32)
        values[:, 0] = np.arange(1, len(sentences) + 1)
        return values


def settings(tmp_path: Path, *, max_length: int = 512) -> RetrievalSettings:
    return RetrievalSettings(
        repository_root=tmp_path,
        max_sequence_length=max_length,
        snowflake_batch_size=2,
        qwen_batch_size=2,
    )


def test_model_specs_are_pinned_and_model_correct() -> None:
    snowflake = get_model_spec("snowflake-native")
    qwen = get_model_spec("qwen-native")
    qwen_768 = get_model_spec("qwen-768")
    assert snowflake.revision == "95c2741"
    assert snowflake.trust_remote_code is True
    assert snowflake.format_query("test") == "query: test"
    assert qwen.revision == "97b0c61"
    assert qwen.padding_side == "left"
    assert qwen.format_query("test").startswith("Instruct:")
    assert "\nQuery:test" in qwen.format_query("test")
    assert qwen.output_dimension == 1024
    assert qwen_768.output_dimension == 768
    assert get_model_spec("snowflake-768") is snowflake
    assert len(model_specs_fingerprint()) == 64


@pytest.mark.parametrize(
    ("model_key", "expected_dimension"),
    [("snowflake-native", 768), ("qwen-native", 1024), ("qwen-768", 768)],
)
def test_provider_shapes_normalizes_and_applies_only_query_prompt(
    tmp_path: Path, model_key: str, expected_dimension: int
) -> None:
    spec = get_model_spec(model_key)
    fake = FakeModel(spec.native_dimension)
    provider = LocalEmbeddingProvider(
        spec, settings(tmp_path), model_factory=lambda _spec: fake
    )
    documents = provider.encode_documents(["one document", "another document"])
    assert documents.shape == (2, expected_dimension)
    assert fake.seen[0] == "one document"
    queries = provider.encode_queries(["a query"])
    assert queries.shape == (1, expected_dimension)
    assert fake.seen[-1] == spec.format_query("a query")
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(queries, axis=1), 1.0)
    assert documents.dtype == np.float32
    assert fake.evaluation_mode is True


def test_provider_rejects_silent_truncation(tmp_path: Path) -> None:
    spec = get_model_spec("snowflake-native")
    provider = LocalEmbeddingProvider(
        spec,
        settings(tmp_path, max_length=32),
        model_factory=lambda _spec: FakeModel(spec.native_dimension),
    )
    with pytest.raises(EmbeddingError, match="exceeding the frozen limit"):
        provider.encode_documents(["word " * 40])


def test_provider_rejects_invalid_native_dimension(tmp_path: Path) -> None:
    spec = get_model_spec("qwen-native")
    provider = LocalEmbeddingProvider(
        spec,
        settings(tmp_path),
        model_factory=lambda _spec: FakeModel(768),
    )
    with pytest.raises(EmbeddingError, match="returned shape"):
        provider.encode_queries(["query"])
