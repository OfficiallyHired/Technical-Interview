from __future__ import annotations

import pytest

from retrieval.evaluation import (
    EncoderCases,
    EvaluationCase,
    mrr_at_k,
    ndcg_at_k,
    paired_cluster_bootstrap,
    precision_at_k,
    recall_at_k,
)


def test_known_retrieval_metrics() -> None:
    grades = {"a": 3, "b": 2, "c": 1, "d": 0}
    assert ndcg_at_k(["a", "b", "c"], grades, 3) == pytest.approx(1.0)
    assert mrr_at_k(["c", "b", "a"], grades, 3) == pytest.approx(0.5)
    assert precision_at_k(["a", "d", "b"], grades, 3) == pytest.approx(2 / 3)
    assert recall_at_k(["a"], grades, 1) == pytest.approx(0.5)


def test_cluster_bootstrap_keeps_profile_queries_together() -> None:
    left = {"a1": 1.0, "a2": 1.0, "b1": 0.0, "b2": 0.0}
    right = {key: 0.0 for key in left}
    profiles = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}
    assert paired_cluster_bootstrap(
        left, right, profiles, samples=1000, seed=7
    ) == pytest.approx((0.0, 1.0))


def test_case_manifest_rejects_profile_leakage() -> None:
    cases = [
        EvaluationCase(
            query_id=f"q-{position}",
            profile_id=f"p-{position // 5}",
            profile_path=f"profiles/{position // 5}.json",
            focus_position=position % 5,
            split="dev" if position < 30 else "test",
            domain="ml",
        )
        for position in range(60)
    ]
    # profile 6 is test; moving one of its focuses to dev must fail.
    cases[30] = cases[30].model_copy(update={"split": "dev"})
    with pytest.raises(ValueError, match="Complete profiles"):
        EncoderCases(cases=cases)
