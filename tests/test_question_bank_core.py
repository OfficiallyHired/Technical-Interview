from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from question_bank.candidates import CandidateAccumulator, pair_id
from question_bank.configuration import DeduplicationConfig, EmbeddingSpec
from question_bank.features import contradiction_guards
from question_bank.io import sha256_text, write_immutable_json
from question_bank.methods.cross_encoder import CrossEncoderScorer
from question_bank.methods.embeddings import EmbeddingCandidateGenerator
from question_bank.methods.fuzzy import FuzzyCandidateGenerator
from question_bank.methods.tfidf import TfidfCandidateGenerator
from question_bank.models import PreparedRecord
from question_bank.normalization import (
    display_question,
    exact_matching_text,
    matching_text,
    matching_tokens,
)


def record(key: str, question: str, answer: str = "A sufficiently useful answer") -> PreparedRecord:
    stable = sha256_text(key)
    return PreparedRecord(
        record_key=stable,
        id=key,
        source_directory="source",
        source_path=f"data/{key}.json",
        source_index=0,
        source_file_sha256="f" * 64,
        original_question=question,
        original_answer=answer,
        raw={
            "id": key,
            "question": question,
            "answer": answer,
            "primary_topic": "ml",
            "topics": ["ml"],
            "seniority": ["junior"],
        },
        display_question=question,
        display_answer=answer,
        matching_question=matching_text(question),
        matching_tokens=list(matching_tokens(question)),
        publication_eligible=True,
    )


def test_normalization_preserves_technical_tokens_and_exact_is_conservative() -> None:
    value = "  Is C++ != C# in .NET 8.0 and model_v2?  "
    assert matching_text(value) == "is c++ != c# in .net 8.0 and model_v2"
    assert {"c++", "c#", ".net", "8.0", "model_v2", "!="} <= set(
        matching_tokens(value)
    )
    assert matching_text("What is a “token”?") == matching_text('What is a "token"?')
    assert exact_matching_text("What is a “token”?") != exact_matching_text(
        'What is a "token"?'
    )


def test_display_repairs_only_known_mojibake() -> None:
    cleaned, warnings = display_question("Whatâ€™s overfitting?")
    assert cleaned == "What’s overfitting?"
    assert warnings == ["mojibake_repaired"]


def test_candidate_merging_is_deterministic() -> None:
    left, right = sorted((sha256_text("left"), sha256_text("right")))
    accumulator = CandidateAccumulator()
    accumulator.add(left, right, method="fuzzy", rank=2, score=0.8)
    accumulator.add(right, left, method="fuzzy", rank=1, score=0.9)
    accumulator.add(left, right, method="tfidf", rank=3, score=0.7)
    pair = next(accumulator.pairs())
    assert pair.pair_id == pair_id(left, right)
    assert [(source.method, source.rank) for source in pair.candidate_sources] == [
        ("fuzzy", 1),
        ("tfidf", 3),
    ]


def test_guards_detect_intent_and_technical_contradictions() -> None:
    guards = contradiction_guards(
        record("a", "What is overfitting in Python 3.10?"),
        record("b", "How can overfitting be prevented in Java 4.0?"),
    )
    assert "definition_vs_mitigation" in guards
    assert "version_mismatch" in guards
    assert "technical_entity_mismatch" in guards


def test_fuzzy_and_tfidf_generate_ranked_candidates() -> None:
    records = [
        record("a", "What is overfitting in machine learning?"),
        record("b", "Explain overfitting in machine learning."),
        record("c", "How do database indexes work?"),
    ]
    fuzzy = list(FuzzyCandidateGenerator(top_k=2, score_cutoff=0).generate(records))
    tfidf = list(TfidfCandidateGenerator("combined", top_k=2, min_df=1).generate(records))
    target = pair_id(records[0].record_key, records[1].record_key)
    assert target in {item.pair_id for item in fuzzy}
    assert target in {item.pair_id for item in tfidf}


def test_embedding_and_cross_encoder_caches_support_fake_providers(tmp_path: Path) -> None:
    records = [record("a", "alpha"), record("b", "alpha two"), record("c", "omega")]

    def factory(_spec: EmbeddingSpec, _revision: str):
        def encode(texts: list[str]) -> np.ndarray:
            values = [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts]
            return np.asarray(values, dtype=np.float32)

        return encode

    generator = EmbeddingCandidateGenerator(
        EmbeddingSpec(key="fake", model_id="fake/model", revision="abcdef1"),
        dataset_fingerprint="d" * 64,
        preprocessing_fingerprint="p" * 64,
        cache_root=tmp_path / "embeddings",
        top_k=1,
        encoder_factory=factory,
    )
    first = list(generator.generate(records))
    second = list(generator.generate(records))
    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]

    calls = 0

    def predict(values: list[tuple[str, str]]) -> list[float]:
        nonlocal calls
        calls += 1
        return [0.75] * len(values)

    scorer = CrossEncoderScorer(
        "fake/cross", "abcdef1", cache_root=tmp_path / "cross", predictor=predict
    )
    scores = scorer.score(first, records)
    assert scorer.score(first, records) == scores
    assert calls == 1


def test_cross_encoder_defaults_target_bounded_cuda_scoring() -> None:
    config = DeduplicationConfig()

    assert config.cross_encoder_top_k == 50
    assert config.cross_encoder_device == "cuda"
    assert config.cross_encoder_batch_size == 8
    assert config.cross_encoder_score_chunk_size == 5_000


def test_cross_encoder_scores_and_resumes_in_bounded_chunks(tmp_path: Path) -> None:
    records = [
        record("chunk-a", "Question A"),
        record("chunk-b", "Question B"),
        record("chunk-c", "Question C"),
        record("chunk-d", "Question D"),
    ]
    accumulator = CandidateAccumulator()
    for index, target in enumerate(records[1:], start=1):
        accumulator.add(
            records[0].record_key,
            target.record_key,
            method="test",
            rank=index,
            score=1.0 / index,
        )
    pairs = list(accumulator.pairs())
    call_sizes: list[int] = []

    def predict(values: list[tuple[str, str]]) -> list[float]:
        call_sizes.append(len(values))
        return [0.5] * len(values)

    scorer = CrossEncoderScorer(
        "fake/cross",
        "abcdef1",
        cache_root=tmp_path / "cross-chunks",
        score_chunk_size=2,
        predictor=predict,
    )
    first = scorer.score(pairs, records)
    second = scorer.score(pairs, records)

    assert first == second
    assert call_sizes == [2, 1]
    cache_directory = scorer.cache_root / scorer.model_fingerprint
    assert len(list(cache_directory.glob("pair_scores-*.jsonl"))) == 2


def test_immutable_write_refuses_divergent_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    write_immutable_json(path, {"value": 1})
    write_immutable_json(path, {"value": 1})
    with pytest.raises(FileExistsError):
        write_immutable_json(path, {"value": 2})
