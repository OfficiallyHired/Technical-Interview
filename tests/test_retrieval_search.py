from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.interview import router as interview_router
from core import CandidateProfile
from knowledge import load_ontology
from retrieval.search.builder import (
    CorpusValidationError,
    build_index,
    load_corpus,
    verify_current,
)
from retrieval.search.config import SearchSettings
from retrieval.search.evaluation import EvaluationCase, EvaluationSet, RetrievalJudgment, evaluate
from retrieval.search.intents import build_intents
from retrieval.search.service import RetrievalService
from retrieval.search.vector import ExactMatrixSearch
from retrieval.text import normalized_tokens


class FakeEncoder:
    def __init__(self, dimension: int = 128) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, value in enumerate(texts):
            for token in normalized_tokens(value):
                position = sum(token.encode("utf-8")) % self.dimension
                vectors[row, position] += 1
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors

    def encode_documents(self, texts) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts) -> np.ndarray:
        return self._encode(texts)


class FakeReranker:
    def score(self, pairs) -> np.ndarray:
        values = []
        for query, question in pairs:
            left = set(normalized_tokens(query))
            right = set(normalized_tokens(question))
            values.append(float(len(left & right)))
        return np.asarray(values, dtype=np.float32)


def question(
    identifier: str,
    text: str,
    topic: str,
    source: str,
    *,
    seniority: list[str] | None = None,
) -> dict[str, object]:
    return {
        "id": identifier,
        "question": text,
        "answer": f"Reference answer for {text}",
        "primary_topic": topic,
        "topics": [topic],
        "topic_labels": [topic.replace("_", " ").title()],
        "ancestors": ["machine_learning"] if topic != "machine_learning" else [],
        "seniority": seniority or ["intern", "junior"],
        "source_title": source,
        "source_url": f"https://example.test/{identifier}",
        "source_focus": topic.replace("_", " "),
    }


@pytest.fixture
def corpus() -> list[dict[str, object]]:
    return [
        question("ml", "What is the bias variance tradeoff in machine learning?", "machine_learning", "ML"),
        question(
            "ml-cross-validation",
            "What is cross validation in machine learning?",
            "machine_learning",
            "ML Validation",
        ),
        question("regression", "What is linear regression?", "linear_regression", "ML"),
        question("trees", "How do decision trees make predictions?", "decision_tree", "Trees"),
        question("pandas", "How do you handle missing data in Pandas?", "pandas", "Pandas"),
        question("tensorflow", "What is a Tensor in TensorFlow?", "tensorflow", "TensorFlow"),
        question("deep", "What is deep learning?", "deep_learning", "Deep Learning"),
        question("unsupervised", "What is unsupervised learning?", "unsupervised_learning", "ML"),
        question("visualization", "What is data visualization?", "data_visualization", "Visualization"),
        question("pytorch", "What is PyTorch?", "pytorch", "PyTorch"),
        question("engineering", "What is data engineering?", "data_engineering", "Data Engineering"),
        question(
            "advanced-pytorch",
            "Design a distributed PyTorch training platform.",
            "pytorch",
            "PyTorch",
            seniority=["senior", "principal"],
        ),
        question(
            "senior-regression",
            "Explain classifier calibration using Platt Scaling and Isotonic Regression.",
            "linear_regression",
            "ML",
            seniority=["senior", "principal"],
        ),
    ]


def settings(tmp_path: Path) -> SearchSettings:
    return SearchSettings(
        state_dir=tmp_path / "retrieval-state",
        embedding_model="fake-encoder",
        reranker_model="fake-reranker",
        embedding_dimension=128,
        semantic_duplicate_threshold=0.99,
    )


def write_corpus(tmp_path: Path, corpus: list[dict[str, object]]) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    return path


def test_rejects_nested_unprocessed_json(tmp_path: Path) -> None:
    path = tmp_path / "nested.json"
    path.write_text(json.dumps({"subcategories": []}), encoding="utf-8")
    with pytest.raises(CorpusValidationError, match="canonical JSON array"):
        load_corpus([path])


def test_build_and_verify_immutable_generation(
    tmp_path: Path, corpus: list[dict[str, object]]
) -> None:
    config = settings(tmp_path)
    result = build_index(
        [write_corpus(tmp_path, corpus)],
        settings=config,
        encoder=FakeEncoder(),
    )
    verified = verify_current(config)
    assert verified["generation"] == result["generation"]
    assert verified["record_count"] == len(corpus)
    assert (config.state_dir / "CURRENT.json").exists()


def test_exact_matrix_search_is_deterministic() -> None:
    backend = ExactMatrixSearch(
        ["b", "a", "c"],
        np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32),
    )
    hits = backend.search(np.asarray([[1, 0]], dtype=np.float32), 2)[0]
    assert [hit.question_id for hit in hits] == ["a", "b"]
    filtered = backend.search(
        np.asarray([[1, 0]], dtype=np.float32),
        2,
        allowed_ids={"b", "c"},
    )[0]
    assert [hit.question_id for hit in filtered] == ["b", "c"]


def test_yasen_intent_keeps_full_classical_ml_requirement() -> None:
    raw = json.loads(
        Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
    )
    profile = CandidateProfile.model_validate(raw)
    intents = build_intents(profile, load_ontology())
    machine_learning = next(intent for intent in intents if intent.topic == "machine learning")
    assert "classical machine learning algorithms" in machine_learning.text
    assert "regression and tree ensembles" in machine_learning.text


def test_full_retrieval_returns_answers_and_foundational_gap_question(
    tmp_path: Path, corpus: list[dict[str, object]]
) -> None:
    config = settings(tmp_path)
    build_index(
        [write_corpus(tmp_path, corpus)],
        settings=config,
        encoder=FakeEncoder(),
    )
    service = RetrievalService(
        settings=config,
        encoder=FakeEncoder(),
        reranker=FakeReranker(),
        warmup=False,
    )
    try:
        profile = CandidateProfile.model_validate_json(
            Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
        )
        response = service.retrieve(profile, limit=10)
        assert len(response.questions) == 10
        assert len({item.id for item in response.questions}) == 10
        assert all(item.answer for item in response.questions)
        assert all("junior" in item.seniority for item in response.questions)
        assert "senior-regression" not in {
            item.id for item in response.questions
        }
        pytorch = [
            item for item in response.questions if "PyTorch" in item.matched_focus_topics
        ]
        assert pytorch
        assert pytorch[0].id == "pytorch"
        assert "advanced-pytorch" not in {item.id for item in pytorch}
        app = FastAPI()
        app.state.retrieval_service = service
        app.include_router(interview_router)
        api_response = TestClient(app).post(
            "/api/v1/interviews/retrieve",
            json={"profile": profile.model_dump(mode="json"), "limit": 10},
        )
        assert api_response.status_code == 200
        assert len(api_response.json()["questions"]) == 10
    finally:
        service.close()


def test_api_reports_unavailable_without_breaking_application() -> None:
    app = FastAPI()
    app.include_router(interview_router)
    client = TestClient(app)
    status = client.get("/api/v1/interviews/status")
    assert status.status_code == 200
    assert status.json()["ready"] is False
    response = client.post("/api/v1/interviews/retrieve", json={})
    assert response.status_code == 422


def test_evaluation_compares_all_retrieval_modes(
    tmp_path: Path, corpus: list[dict[str, object]]
) -> None:
    config = settings(tmp_path)
    build_index(
        [write_corpus(tmp_path, corpus)], settings=config, encoder=FakeEncoder()
    )
    service = RetrievalService(
        settings=config,
        encoder=FakeEncoder(),
        reranker=FakeReranker(),
        warmup=False,
    )
    try:
        profile_path = Path("data/AI_QA_DS/yasen.json").resolve()
        result = evaluate(
            service,
            EvaluationSet(
                cases=[
                    EvaluationCase(
                        id="yasen-smoke",
                        profile_path=profile_path,
                        judgments=[
                            RetrievalJudgment(
                                intent_position=0,
                                question_id="ml",
                                relevance=3,
                                seniority_appropriate=True,
                                gap_suitable=False,
                            )
                        ],
                    )
                ]
            ),
        )
        assert set(result["summary"]) == {
            "metadata",
            "bm25",
            "dense",
            "hybrid",
            "hybrid_rerank",
        }
    finally:
        service.close()


@pytest.mark.scale
@pytest.mark.skipif(
    os.environ.get("RUN_RETRIEVAL_SCALE_TEST") != "1",
    reason="Set RUN_RETRIEVAL_SCALE_TEST=1 to run the 20k exact-search benchmark",
)
def test_exact_search_handles_20k_questions_under_two_seconds() -> None:
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(20_000, 768)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[:10]
    backend = ExactMatrixSearch([str(value) for value in range(20_000)], vectors)
    backend.search(queries[:1], 40)
    started = time.perf_counter()
    results = backend.search(queries, 40)
    elapsed = time.perf_counter() - started
    assert all(len(group) == 40 for group in results)
    assert elapsed < 2.0


@pytest.mark.skipif(
    os.environ.get("RUN_RETRIEVAL_MODEL_TEST") != "1",
    reason="Set RUN_RETRIEVAL_MODEL_TEST=1 after building the production index",
)
def test_real_models_retrieve_yasen_profile() -> None:
    service = RetrievalService()
    try:
        profile = CandidateProfile.model_validate_json(
            Path("data/AI_QA_DS/yasen.json").read_text(encoding="utf-8")
        )
        response = service.retrieve(profile, limit=10)
        assert len(response.questions) == 10
        assert len({question.id for question in response.questions}) == 10
        assert all(question.answer for question in response.questions)
        target = profile.jd_requirements.seniority_level
        assert target is not None
        assert all(target in question.seniority for question in response.questions)
        assert response.retrieval_time_ms < 2_000
        assert any(
            "PyTorch" in question.matched_focus_topics
            for question in response.questions
        )
    finally:
        service.close()
