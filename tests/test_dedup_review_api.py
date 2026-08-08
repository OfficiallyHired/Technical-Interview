from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from retrieval.dedup.config import DedupConfig, DedupPaths
from retrieval.dedup.embeddings import HashingTestEncoder
from retrieval.dedup.index import NumpySemanticIndex
from retrieval.dedup.review import create_review_app
from retrieval.dedup.workflow import DedupService


def test_review_api_persists_and_undoes_decisions(tmp_path: Path) -> None:
    dimension = 16
    service = DedupService(
        paths=DedupPaths(tmp_path / "state"),
        config=DedupConfig(
            model_name="test",
            embedding_dimension=dimension,
            semantic_neighbours=3,
            lexical_neighbours=3,
            initial_review_target=10,
        ),
        encoder=HashingTestEncoder(dimension),
        persistent_index=NumpySemanticIndex(dimension),
        index_factory=lambda: NumpySemanticIndex(dimension),
    )
    source = tmp_path / "questions.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "a",
                    "question": "What is Python?",
                    "answer": "Python is a programming language.",
                    "primary_topic": "python",
                    "topics": ["python"],
                },
                {
                    "id": "b",
                    "question": "Define the Python language.",
                    "answer": "Python is a programming language.",
                    "primary_topic": "python",
                    "topics": ["python"],
                },
                {
                    "id": "c",
                    "question": "How does a SQL database index work?",
                    "answer": "An index accelerates database lookups.",
                    "primary_topic": "sql",
                    "topics": ["sql"],
                },
            ]
        ),
        encoding="utf-8",
    )
    batch_id = str(service.initialize(source)["batch_id"])
    service.calibrator.select_uncalibrated_review(batch_id)
    pair = service.catalog.candidates(batch_id, review=True)[0]

    client = TestClient(create_review_app(service))
    response = client.get(f"/api/pairs/{batch_id}?queue=review&decision=pending")
    assert response.status_code == 200
    assert response.json()["total"] >= 1
    initial_pending = response.json()["total"]
    raw_pairs = service.catalog.candidates(batch_id)
    expected_and = sum(
        pair.question_cosine >= 0.5 and pair.answer_lexical_similarity >= 0.5
        for pair in raw_pairs
    )
    expected_or = sum(
        pair.question_cosine >= 0.5 or pair.answer_lexical_similarity >= 0.5
        for pair in raw_pairs
    )
    raw_and = client.get(
        f"/api/pairs/{batch_id}",
        params={
            "queue": "raw",
            "decision": "all",
            "filter_mode": "and",
            "min_question_cosine": 0.5,
            "min_answer_lexical": 0.5,
            "limit": 100,
        },
    )
    assert raw_and.status_code == 200
    assert raw_and.json()["total"] == expected_and
    if raw_and.json()["items"]:
        features = raw_and.json()["items"][0]["pair"]
        assert "question_lexical_similarity" in features
        assert "answer_lexical_similarity" in features
    raw_or = client.get(
        f"/api/pairs/{batch_id}",
        params={
            "queue": "raw",
            "decision": "all",
            "filter_mode": "or",
            "min_question_cosine": 0.5,
            "min_answer_lexical": 0.5,
            "limit": 100,
        },
    )
    assert raw_or.status_code == 200
    assert raw_or.json()["total"] == expected_or
    assert expected_or >= expected_and
    saved = client.put(
        f"/api/pair/{pair.pair_id}",
        json={"decision": "duplicate", "preferred_id": "a"},
    )
    assert saved.status_code == 200
    assert client.get(f"/api/progress/{batch_id}").json()["duplicate"] == 1
    assert client.delete(f"/api/pair/{pair.pair_id}").status_code == 200
    assert client.get(f"/api/progress/{batch_id}").json()["pending"] == initial_pending
    service.close()
