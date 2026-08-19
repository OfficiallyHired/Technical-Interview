from __future__ import annotations

from collections import Counter

import pytest
from test_question_bank_core import record

from question_bank.candidates import CandidatePair, CandidateSource, pair_id
from question_bank.configuration import BenchmarkStrata
from question_bank.evaluation.benchmark import (
    BenchmarkPair,
    build_benchmark_pool,
    component_split,
)
from question_bank.evaluation.calibration import (
    calibration_summary,
    development_calibration_rows,
    select_hard_audit_pair_ids,
)
from question_bank.evaluation.metrics import binary_metrics, wilson_lower_bound
from question_bank.evaluation.reporting import (
    evaluate_calibration_evidence,
    evaluate_evidence,
)
from question_bank.evaluation.thresholds import (
    select_precision_constrained_threshold,
    threshold_experiment,
)
from question_bank.io import sha256_text
from question_bank.models import PairEvidence


def benchmark_evidence(
    left,
    right,
    methods: list[str],
    *,
    exact: bool = False,
    guards: list[str] | None = None,
    answer_similarity: float = 0.5,
) -> PairEvidence:
    left_key, right_key = sorted((left.record_key, right.record_key))
    sources = [
        CandidateSource(method=method, rank=index, score=0.9 - index * 0.01)
        for index, method in enumerate(methods, start=1)
    ]
    pair = CandidatePair(
        pair_id=pair_id(left_key, right_key),
        left_record_key=left_key,
        right_record_key=right_key,
        candidate_sources=sources,
        exact_match=exact,
    )
    return PairEvidence(
        **pair.model_dump(exclude={"schema_version"}),
        run_id="benchmark-test",
        features={
            **{source.method: source.score for source in sources},
            "fuzzy_ratio": 0.9,
            "token_sort_ratio": 0.85,
            "answer_similarity": answer_similarity,
        },
        guards=guards or [],
        preprocessing_fingerprint="p" * 64,
    )


def test_informative_benchmark_sampling_is_deterministic_and_diverse() -> None:
    records = [record(f"benchmark-{index}", f"Question {index}?") for index in range(14)]
    evidence = [
        benchmark_evidence(records[0], records[1], ["exact_raw_question"], exact=True),
        benchmark_evidence(
            records[2],
            records[3],
            [
                "fuzzy_ratio",
                "tfidf_word_cosine",
                "embedding_minilm_cosine",
                "embedding_mpnet_cosine",
            ],
        ),
        benchmark_evidence(records[4], records[5], ["embedding_minilm_cosine"]),
        benchmark_evidence(records[6], records[7], ["fuzzy_ratio"]),
        benchmark_evidence(
            records[8],
            records[9],
            ["fuzzy_ratio", "embedding_minilm_cosine"],
            guards=["negation_mismatch"],
        ),
        benchmark_evidence(
            records[10],
            records[11],
            ["fuzzy_ratio", "embedding_minilm_cosine"],
            answer_similarity=0.1,
        ),
    ]
    strata = BenchmarkStrata(
        exact_control=1,
        high_consensus=1,
        semantic_only=1,
        lexical_only=1,
        guarded_hard_negative=1,
        boundary_disagreement=1,
        random_negative=1,
    )

    first = build_benchmark_pool(
        evidence, records, strata, seed=7, max_pairs_per_record=1
    )
    second = build_benchmark_pool(
        evidence, records, strata, seed=7, max_pairs_per_record=1
    )

    assert first == second
    assert Counter(item.stratum for item in first) == {
        "exact_control": 1,
        "high_consensus": 1,
        "semantic_only": 1,
        "lexical_only": 1,
        "guarded_hard_negative": 1,
        "boundary_disagreement": 1,
        "random_negative": 1,
    }
    assert len({item.pair_id for item in first}) == len(first)
    endpoint_counts = Counter(
        key for item in first for key in (item.left_record_key, item.right_record_key)
    )
    assert max(endpoint_counts.values()) == 1
    evidence_ids = {item.pair_id for item in evidence}
    random_pair = next(item for item in first if item.stratum == "random_negative")
    assert random_pair.pair_id not in evidence_ids
    assert all(item.selection_reason for item in first)


def test_component_split_prevents_question_leakage() -> None:
    pairs = [
        BenchmarkPair("ab", "a", "b", "exact"),
        BenchmarkPair("bc", "b", "c", "fuzzy"),
        BenchmarkPair("de", "d", "e", "random_negative"),
    ]
    split = component_split(pairs, seed=7)
    assert split["ab"] == split["bc"]


def test_threshold_selection_prioritizes_precision_constraint() -> None:
    labels = [1] * 80 + [0] * 20
    scores = [0.99] * 60 + [0.7] * 20 + [0.8] * 20
    rows = threshold_experiment(labels, scores)
    selected = select_precision_constrained_threshold(
        rows, minimum_precision=0.98, minimum_wilson_lower=0.93
    )
    assert selected is not None
    assert selected["precision"] == 1.0
    assert selected["recall"] == 0.75


def test_metrics_include_false_positive_cost_and_wilson_bound() -> None:
    result = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert 0 < wilson_lower_bound(98, 100) < 0.98


def test_calibration_preserves_development_and_balances_hard_audit() -> None:
    rows = [
        {
            "pair_id": sha256_text(f"guard-{index}"),
            "split": "development",
            "stratum": "guarded_hard_negative",
            "selection_reason": "guard:scope_mismatch",
        }
        for index in range(116)
    ]
    rows += [
        {
            "pair_id": sha256_text(f"boundary-{index}"),
            "split": "development",
            "stratum": "boundary_disagreement",
            "selection_reason": "question_answer_disagreement:middle",
        }
        for index in range(95)
    ]
    rows += [
        {
            "pair_id": sha256_text(f"other-{index}"),
            "split": "development",
            "stratum": "high_consensus",
            "selection_reason": "lexical_and_semantic_multi_method_agreement",
        }
        for index in range(272)
    ]
    rows.append(
        {
            "pair_id": sha256_text("test-pair"),
            "split": "test",
            "stratum": "boundary_disagreement",
            "selection_reason": "question_answer_disagreement:high",
        }
    )

    calibration = development_calibration_rows(rows)
    first = select_hard_audit_pair_ids(calibration, count=100, seed=7)
    second = select_hard_audit_pair_ids(calibration, count=100, seed=7)
    summary = calibration_summary(calibration, first)

    assert len(calibration) == 483
    assert first == second
    assert summary["hard_audit_pair_count"] == 100
    assert summary["hard_audit_strata"] == {
        "boundary_disagreement": 50,
        "guarded_hard_negative": 50,
    }
    assert sha256_text("test-pair") not in {row["pair_id"] for row in calibration}


def test_calibration_evaluation_never_reports_test_metrics() -> None:
    evidence: list[PairEvidence] = []
    gold: list[dict[str, object]] = []
    for index in range(100):
        identifier = sha256_text(f"calibration-{index}")
        left_key = sha256_text(f"left-{index}")
        right_key = sha256_text(f"right-{index}")
        left_key, right_key = sorted((left_key, right_key))
        evidence.append(
            PairEvidence(
                pair_id=identifier,
                left_record_key=left_key,
                right_record_key=right_key,
                candidate_sources=[],
                run_id="calibration-test",
                features={"model_score": 0.9 if index < 80 else 0.1},
                preprocessing_fingerprint="p" * 64,
            )
        )
        gold.append(
            {
                "pair_id": identifier,
                "split": "development",
                "label": "DUPLICATE" if index < 80 else "NOT_DUPLICATE",
                "left_record_key": left_key,
                "right_record_key": right_key,
            }
        )

    result = evaluate_calibration_evidence(evidence, gold, score_feature="model_score")

    assert result["status"] == "CALIBRATED"
    assert result["evaluation_scope"] == "DEVELOPMENT_ONLY"
    assert result["test_pair_count"] == 0
    assert result["test_metrics"] is None
    with pytest.raises(ValueError, match="both development and test"):
        evaluate_evidence(evidence, gold, score_feature="model_score")
