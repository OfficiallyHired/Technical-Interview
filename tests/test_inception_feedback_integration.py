from __future__ import annotations

import asyncio
import os

import pytest

from evaluation.engine.feedback import generate_feedback
from evaluation.engine.models import ClaimBasedScore, EvaluationReport, RubricScore


@pytest.mark.integration
def test_inception_feedback_live() -> None:
    if not os.environ.get("INCEPTION_API_KEY") or os.environ.get(
        "RUN_INCEPTION_FEEDBACK_INTEGRATION"
    ) != "1":
        pytest.skip(
            "set INCEPTION_API_KEY and RUN_INCEPTION_FEEDBACK_INTEGRATION=1 to run"
        )

    report = EvaluationReport(
        question="What is binary search?",
        ground_truth="Binary search repeatedly halves a sorted search interval.",
        answer="It finds an item in sorted data by repeatedly checking the middle.",
        results={
            "correctness": ClaimBasedScore(score=5.0, reasoning="All claims matched."),
            "completeness": ClaimBasedScore(score=4.0, reasoning="One detail was omitted."),
            "clarity": RubricScore(score=5.0, reasoning="The answer was clear."),
            "coherence": RubricScore(score=5.0, reasoning="The answer was coherent."),
            "depth": RubricScore(score=3.0, reasoning="Complexity was not explained."),
        },
    )

    feedback = asyncio.run(generate_feedback(report, "mercury-2"))

    assert all(
        getattr(feedback, criterion).status == "available"
        for criterion in ("clarity", "coherence", "depth")
    )
