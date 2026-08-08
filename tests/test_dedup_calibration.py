from __future__ import annotations

from pathlib import Path

from retrieval.dedup.calibration import DuplicateCalibrator
from retrieval.dedup.catalog import RecordCatalog
from retrieval.dedup.config import DedupConfig, DedupPaths
from retrieval.dedup.models import CandidatePair, Decision, QuestionRecord
from retrieval.dedup.normalization import pair_id, sha256_text


def _record(record_id: str, vector_key: int) -> QuestionRecord:
    raw = {
        "id": record_id,
        "question": f"Question {record_id}?",
        "answer": f"Answer {record_id}",
    }
    return QuestionRecord(
        id=record_id,
        question=str(raw["question"]),
        answer=str(raw["answer"]),
        raw=raw,
        content_hash=sha256_text(record_id),
        normalized_question=f"question {record_id}",
        question_hash=sha256_text(f"question {record_id}"),
        answer_hash=sha256_text(f"answer {record_id}"),
        fts_text=record_id,
        batch_id="batch",
        vector_key=vector_key,
        original_order=vector_key,
    )


def _pair(index: int, *, duplicate: bool) -> CandidatePair:
    left = f"left-{index}"
    right = f"right-{index}"
    high = 0.95 if duplicate else 0.25
    return CandidatePair(
        pair_id=pair_id(left, right),
        batch_id="batch",
        left_id=left,
        right_id=right,
        scope="new_to_new",
        question_cosine=high,
        answer_cosine=high,
        question_lexical_similarity=high,
        answer_lexical_similarity=high,
        token_jaccard=high,
        primary_topic_same=float(duplicate),
        topic_jaccard=high,
        ancestor_jaccard=high,
        same_source=0.0,
        question_length_ratio=0.95,
        score=high,
        rank=index + 1,
        calibration=True,
    )


def test_calibration_trains_persists_and_selects_review(
    tmp_path: Path,
) -> None:
    paths = DedupPaths(tmp_path / "state")
    paths.create()
    config = DedupConfig(
        model_name="test",
        embedding_dimension=8,
        min_calibration_class=2,
        initial_review_target=8,
    )
    with RecordCatalog(paths.catalog) as catalog:
        pairs = [_pair(index, duplicate=index < 4) for index in range(8)]
        records = []
        for key, record_id in enumerate(
            [value for pair in pairs for value in (pair.left_id, pair.right_id)],
            start=1,
        ):
            records.append(_record(record_id, key))
        catalog.stage_batch(
            batch_id="batch",
            batch_hash="hash",
            input_path="input.json",
            model_name="test",
            preprocessing_version=config.preprocessing_version,
            records=records,
            is_initial=True,
        )
        catalog.save_candidates(pairs)
        for index, candidate in enumerate(pairs):
            decision = Decision.DUPLICATE if index < 4 else Decision.DISTINCT
            preferred = candidate.left_id if decision is Decision.DUPLICATE else None
            catalog.save_decision(candidate.pair_id, decision, preferred)

        result = DuplicateCalibrator(catalog, paths, config).train("batch")
        assert result.training_size == 8
        assert result.positives == 4
        assert result.negatives == 4
        assert result.recall >= config.target_duplicate_recall
        assert paths.classifier.exists()
        assert paths.classifier_manifest.exists()
        reviewed = catalog.candidates("batch", review=True)
        assert len(reviewed) == 4
        assert all(pair.question_cosine == 0.95 for pair in reviewed)


def test_calibration_queue_trims_legacy_oversized_pending_queue(
    tmp_path: Path,
) -> None:
    paths = DedupPaths(tmp_path / "state")
    paths.create()
    config = DedupConfig(
        model_name="test",
        embedding_dimension=8,
        calibration_initial_size=10,
        calibration_extension_size=5,
        calibration_max_size=30,
    )
    with RecordCatalog(paths.catalog) as catalog:
        pairs = [_pair(index, duplicate=index < 10) for index in range(20)]
        records = []
        for key, record_id in enumerate(
            [value for pair in pairs for value in (pair.left_id, pair.right_id)],
            start=1,
        ):
            records.append(_record(record_id, key))
        catalog.stage_batch(
            batch_id="batch",
            batch_hash="hash",
            input_path="input.json",
            model_name="test",
            preprocessing_version=config.preprocessing_version,
            records=records,
            is_initial=True,
        )
        catalog.save_candidates(pairs)
        catalog.mark_candidate_flags(
            [pair.pair_id for pair in pairs],
            calibration=True,
        )

        selected = DuplicateCalibrator(
            catalog,
            paths,
            config,
        ).ensure_calibration_queue("batch")

        assert selected == 10
        assert len(catalog.candidates("batch", calibration=True)) == 10
