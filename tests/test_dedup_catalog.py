from __future__ import annotations

from pathlib import Path

import pytest

from retrieval.dedup.catalog import RecordCatalog, RecordConflictError
from retrieval.dedup.models import QuestionRecord
from retrieval.dedup.normalization import normalize_text, sha256_text


def _record(
    record_id: str,
    question: str,
    *,
    batch_id: str = "batch",
    vector_key: int = 1,
) -> QuestionRecord:
    answer = f"Answer for {question}"
    normalized = normalize_text(question)
    raw = {
        "id": record_id,
        "question": question,
        "answer": answer,
        "topics": ["python"],
        "primary_topic": "python",
    }
    return QuestionRecord(
        id=record_id,
        question=question,
        answer=answer,
        raw=raw,
        content_hash=sha256_text(str(raw)),
        normalized_question=normalized,
        question_hash=sha256_text(normalized),
        answer_hash=sha256_text(normalize_text(answer)),
        fts_text=normalized,
        batch_id=batch_id,
        vector_key=vector_key,
        original_order=vector_key,
    )


def test_catalog_stages_and_finds_lexical_and_exact_neighbours(
    tmp_path: Path,
) -> None:
    with RecordCatalog(tmp_path / "catalog.sqlite3") as catalog:
        records = [
            _record("a", "How are Python arguments passed?", vector_key=1),
            _record(
                "b",
                "How are arguments passed in Python?",
                vector_key=2,
            ),
        ]
        catalog.stage_batch(
            batch_id="batch",
            batch_hash="hash",
            input_path="input.json",
            model_name="test",
            preprocessing_version="v1",
            records=records,
            is_initial=True,
        )
        assert catalog.lexical_neighbours(records[0], limit=5) == ["b"]
        assert catalog.records_for_batch("batch")[0].id == "a"


def test_catalog_rejects_existing_id_with_changed_content(tmp_path: Path) -> None:
    with RecordCatalog(tmp_path / "catalog.sqlite3") as catalog:
        first = _record("a", "What is Python?", batch_id="one", vector_key=1)
        catalog.stage_batch(
            batch_id="one",
            batch_hash="one-hash",
            input_path="one.json",
            model_name="test",
            preprocessing_version="v1",
            records=[first],
            is_initial=True,
        )
        changed = _record("a", "What is SQL?", batch_id="two", vector_key=2)
        with pytest.raises(RecordConflictError):
            catalog.stage_batch(
                batch_id="two",
                batch_hash="two-hash",
                input_path="two.json",
                model_name="test",
                preprocessing_version="v1",
                records=[changed],
                is_initial=False,
            )
