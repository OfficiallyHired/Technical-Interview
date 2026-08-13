from __future__ import annotations

import asyncio
import re

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from core.llm import get_inception_api_key
from core.schemas.dialogue import QuestionRecord
from core.schemas.evaluation_models import (
    ClaimBasedScore,
    CriterionFeedback,
    EvaluationFeedback,
    EvaluationReport,
    RubricScore,
)
from report.feedback import FEEDBACK_CRITERIA, generate_feedback


def _report() -> EvaluationReport:
    claim_score = ClaimBasedScore(
        score=4.0,
        reasoning="Four of five claims were covered.",
        details=[],
    )
    return EvaluationReport(
        question="Explain the concept.",
        ground_truth="REFERENCE_SECRET with the complete explanation.",
        answer="A clear but incomplete candidate answer.",
        results={
            "correctness": claim_score,
            "completeness": claim_score,
            "clarity": RubricScore(reasoning="Clear wording.", score=5.0),
            "coherence": RubricScore(reasoning="Logical order.", score=5.0),
            "depth": RubricScore(reasoning="Some mechanisms are missing.", score=3.0),
        },
    )


class _FeedbackLLM:
    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.prompts: dict[str, str] = {}
        self.active = 0
        self.max_active = 0

    def invoke(self, _input):  # pragma: no cover - only marks this as a chat-like model
        raise NotImplementedError

    def with_structured_output(self, schema):
        async def respond(prompt_value):
            messages = prompt_value.to_messages()
            prompt_text = "\n".join(str(message.content) for message in messages)
            match = re.search(r"CRITERION: (\w+)", prompt_text)
            assert match is not None
            criterion = match.group(1)
            self.prompts[criterion] = prompt_text
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(0.01)
                if criterion in self.failing:
                    raise RuntimeError(f"simulated {criterion} failure")
                return schema(
                    summary=f"Candidate-facing {criterion} feedback.",
                    improvement_actions=[f"Improve {criterion}."],
                )
            finally:
                self.active -= 1

        return RunnableLambda(respond)


def test_generate_feedback_runs_three_parallel_criterion_calls() -> None:
    llm = _FeedbackLLM()

    feedback = asyncio.run(generate_feedback(_report(), llm))

    assert set(llm.prompts) == set(FEEDBACK_CRITERIA)
    assert llm.max_active == 3
    for criterion in FEEDBACK_CRITERIA:
        item = getattr(feedback, criterion)
        assert item.status == "available"
        assert criterion in item.summary
        assert "authoritative" in llm.prompts[criterion].lower()
        assert "never recalculate" in llm.prompts[criterion]

    assert "REFERENCE_SECRET" in llm.prompts["depth"]
    for criterion in ("clarity", "coherence"):
        assert "REFERENCE_SECRET" not in llm.prompts[criterion]


def test_generate_feedback_isolates_one_criterion_failure() -> None:
    feedback = asyncio.run(generate_feedback(_report(), _FeedbackLLM({"depth"})))

    assert feedback.depth.status == "unavailable"
    assert feedback.depth.improvement_actions == []
    assert "temporarily unavailable" in feedback.depth.summary
    assert feedback.clarity.status == "available"
    assert feedback.coherence.status == "available"


def test_feedback_serializes_only_requested_rubrics() -> None:
    feedback = asyncio.run(generate_feedback(_report(), _FeedbackLLM()))

    assert set(feedback.model_dump(mode="json")) == {"clarity", "coherence", "depth"}


def test_feedback_models_are_bounded_and_feedback_is_required() -> None:
    with pytest.raises(ValidationError):
        CriterionFeedback(
            summary="Too many actions.",
            improvement_actions=["one", "two", "three", "four"],
        )

    item = CriterionFeedback(summary="Concise feedback.")
    record = QuestionRecord(
        question="Question",
        ground_truth="Reference",
        node_id=None,
        main_answer="Answer",
        combined_answer="Answer",
        final_scores={
            "clarity": RubricScore(reasoning="Clear.", score=5.0),
        },
        feedback=EvaluationFeedback(clarity=item, coherence=item, depth=item),
    )
    assert record.feedback is not None
    assert "feedback" in record.model_dump(mode="json")

    # feedback is now strictly required -- a record without it is invalid.
    with pytest.raises(ValidationError):
        QuestionRecord(
            question="Question",
            ground_truth="Reference",
            node_id=None,
            main_answer="Answer",
            combined_answer="Answer",
            final_scores={"clarity": RubricScore(reasoning="Clear.", score=5.0)},
        )


def test_inception_key_has_no_embedded_fallback(monkeypatch) -> None:
    monkeypatch.delenv("INCEPTION_API_KEY", raising=False)

    with pytest.raises(ValueError, match="INCEPTION_API_KEY is required"):
        get_inception_api_key()
