from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval.dedup.catalog import CatalogError
from retrieval.dedup.config import DedupConfig, DedupPaths
from retrieval.dedup.embeddings import HashingTestEncoder
from retrieval.dedup.index import NumpySemanticIndex
from retrieval.dedup.models import Decision
from retrieval.dedup.workflow import DedupService


def _question(
    record_id: str,
    question: str,
    answer: str,
    topic: str,
) -> dict[str, object]:
    return {
        "id": record_id,
        "question": question,
        "answer": answer,
        "primary_topic": topic,
        "topics": [topic],
        "ancestors": [],
        "topic_scores": {topic: 1.0},
        "source_url": f"https://example.test/{record_id}",
        "source_title": record_id,
        "seniority": ["junior"],
        "answer_chars": len(answer),
        "code_removed": False,
        "has_table": False,
    }


@pytest.fixture
def service(tmp_path: Path):
    dimension = 32
    config = DedupConfig(
        model_name="test-hashing",
        embedding_dimension=dimension,
        semantic_neighbours=5,
        lexical_neighbours=5,
        initial_review_target=100,
        verification_queries=10,
        verification_recall=1.0,
    )
    instance = DedupService(
        paths=DedupPaths(tmp_path / "state"),
        config=config,
        encoder=HashingTestEncoder(dimension),
        persistent_index=NumpySemanticIndex(dimension),
        index_factory=lambda: NumpySemanticIndex(dimension),
    )
    yield instance
    instance.close()


def _resolve_review(
    service: DedupService,
    batch_id: str,
    *,
    duplicate_ids: set[str] | None = None,
    preferred_id: str | None = None,
) -> None:
    duplicate_ids = duplicate_ids or set()
    service.calibrator.select_uncalibrated_review(batch_id)
    for pair in service.catalog.candidates(batch_id, review=True):
        if {pair.left_id, pair.right_id} == duplicate_ids:
            assert preferred_id is not None
            service.catalog.save_decision(
                pair.pair_id, Decision.DUPLICATE, preferred_id
            )
        else:
            service.catalog.save_decision(pair.pair_id, Decision.DISTINCT, None)


def test_initial_review_finalize_and_incremental_replacement(
    service: DedupService, tmp_path: Path
) -> None:
    initial = [
        _question(
            "supervised-a",
            "Explain supervised and unsupervised learning.",
            "Supervised learning uses labels; unsupervised learning does not.",
            "machine_learning",
        ),
        _question(
            "supervised-b",
            "What is the difference between supervised and unsupervised learning?",
            "The difference is whether the training data has labels.",
            "machine_learning",
        ),
        _question(
            "indexes",
            "What are the different types of indexes in SQL?",
            "Common indexes include clustered and non-clustered indexes.",
            "sql",
        ),
        _question(
            "joins",
            "What are the different types of joins in SQL?",
            "Common joins include inner, left, right, and full joins.",
            "sql",
        ),
    ]
    initial_path = tmp_path / "initial.json"
    initial_path.write_text(json.dumps(initial), encoding="utf-8")
    initialized = service.initialize(initial_path)
    initial_batch = str(initialized["batch_id"])
    pairs = service.catalog.candidates(initial_batch)
    assert any(
        {pair.left_id, pair.right_id} == {"supervised-a", "supervised-b"}
        for pair in pairs
    )
    _resolve_review(
        service,
        initial_batch,
        duplicate_ids={"supervised-a", "supervised-b"},
        preferred_id="supervised-a",
    )
    result = service.finalize(initial_batch)
    assert result["removed"] == 1
    assert {record.id for record in service.catalog.active_records()} == {
        "supervised-a",
        "indexes",
        "joins",
    }
    assert service.verify_index()["recall_at_3"] == 1.0

    addition = [
        _question(
            "indexes-better",
            "Describe the types of SQL indexes.",
            "SQL supports clustered, non-clustered, unique, and composite indexes.",
            "sql",
        )
    ]
    addition_path = tmp_path / "addition.jsonl"
    addition_path.write_text(json.dumps(addition[0]) + "\n", encoding="utf-8")
    ingested = service.ingest(addition_path)
    addition_batch = str(ingested["batch_id"])
    addition_pairs = service.catalog.candidates(addition_batch)
    assert addition_pairs
    assert all(pair.scope == "new_to_existing" for pair in addition_pairs)
    assert all(
        "indexes-better" in {pair.left_id, pair.right_id} for pair in addition_pairs
    )
    _resolve_review(
        service,
        addition_batch,
        duplicate_ids={"indexes", "indexes-better"},
        preferred_id="indexes-better",
    )
    result = service.finalize(addition_batch)
    assert result["removed"] == 1
    assert {record.id for record in service.catalog.active_records()} == {
        "supervised-a",
        "indexes-better",
        "joins",
    }
    mapping = service.catalog.connection.execute(
        "SELECT canonical_id FROM canonical_map WHERE removed_id = 'indexes'"
    ).fetchone()
    assert mapping["canonical_id"] == "indexes-better"

    replacement = [
        _question(
            "supervised-new",
            "Compare supervised learning with unsupervised learning.",
            "Supervised data is labelled, while unsupervised data is not.",
            "machine_learning",
        )
    ]
    replacement_path = tmp_path / "replacement.json"
    replacement_path.write_text(json.dumps(replacement), encoding="utf-8")
    replacement_batch = str(service.ingest(replacement_path)["batch_id"])
    _resolve_review(
        service,
        replacement_batch,
        duplicate_ids={"supervised-a", "supervised-new"},
        preferred_id="supervised-new",
    )
    service.finalize(replacement_batch)
    mappings = {
        row["removed_id"]: row["canonical_id"]
        for row in service.catalog.connection.execute(
            "SELECT removed_id, canonical_id FROM canonical_map "
            "WHERE removed_id IN ('supervised-a', 'supervised-b')"
        ).fetchall()
    }
    assert mappings == {
        "supervised-a": "supervised-new",
        "supervised-b": "supervised-new",
    }


def test_finalize_blocks_pending_and_unsure(
    service: DedupService, tmp_path: Path
) -> None:
    records = [
        _question("a", "What is Python?", "Python is a language.", "python"),
        _question("b", "Define Python.", "Python is a language.", "python"),
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    batch_id = str(service.initialize(path)["batch_id"])
    service.calibrator.select_uncalibrated_review(batch_id)
    with pytest.raises(CatalogError, match="pending"):
        service.finalize(batch_id)
    pair = service.catalog.candidates(batch_id, review=True)[0]
    service.catalog.save_decision(pair.pair_id, Decision.UNSURE, None)
    with pytest.raises(CatalogError, match="unsure"):
        service.finalize(batch_id)
