from __future__ import annotations

import asyncio

from dialogue import orchestrator
from dialogue.orchestrator import Interviewer
from core.schemas.evaluation_models import (
    ClaimBasedScore,
    CriterionFeedback,
    EvaluationFeedback,
    EvaluationReport,
    RubricScore,
)
from core.schemas.retrieval import RetrievedQuestion


def _question() -> RetrievedQuestion:
    return RetrievedQuestion(
        rank=1,
        id="q1",
        question="Question",
        answer="Reference",
        primary_topic="topic",
        selection_reason="test",
    )


def _report(*, completeness: float = 5.0) -> EvaluationReport:
    return EvaluationReport(
        question="Question",
        ground_truth="Reference",
        answer="Answer",
        results={
            "correctness": ClaimBasedScore(score=5.0, reasoning="Correct."),
            "completeness": ClaimBasedScore(
                score=completeness,
                reasoning="Completeness result.",
            ),
            "clarity": RubricScore(reasoning="Clear.", score=5.0),
            "coherence": RubricScore(reasoning="Coherent.", score=5.0),
            "depth": RubricScore(reasoning="Deep.", score=5.0),
        },
    )


def _feedback() -> EvaluationFeedback:
    item = CriterionFeedback(summary="Useful feedback.")
    return EvaluationFeedback(
        clarity=item,
        coherence=item,
        depth=item,
    )


def test_feedback_is_generated_once_when_question_is_finalized(monkeypatch) -> None:
    generated_for: list[EvaluationReport] = []
    report = _report()

    async def fake_run_evaluation(*_args, **_kwargs):
        return report

    async def fake_generate_feedback(current_report, _model):
        generated_for.append(current_report)
        return _feedback()

    monkeypatch.setattr(orchestrator, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(orchestrator, "generate_feedback", fake_generate_feedback)
    monkeypatch.setattr(orchestrator.persona, "closing", lambda: "Goodbye")

    interviewer = Interviewer(
        [_question()],
        feedback_model=object(),
    )
    asyncio.run(interviewer.submit_answer("Answer"))

    # One feedback call for the finalized question, attached to its record (feedback
    # runs in the background and is collected at the end of the interview).
    assert generated_for == [report]
    record = interviewer.transcript[0]
    assert record.feedback is not None
    assert record.final_scores == report.results


def test_feedback_is_skipped_until_follow_up_sequence_finishes(monkeypatch) -> None:
    reports = [_report(completeness=2.0), _report(completeness=5.0)]
    feedback_calls = 0

    async def fake_run_evaluation(*_args, **_kwargs):
        return reports.pop(0)

    async def fake_generate_feedback(_report, _model):
        nonlocal feedback_calls
        feedback_calls += 1
        return _feedback()

    monkeypatch.setattr(orchestrator, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(orchestrator, "generate_feedback", fake_generate_feedback)
    monkeypatch.setattr(
        orchestrator.nlg,
        "generate_follow_up",
        lambda *_args, **_kwargs: "Can you add the missing detail?",
    )
    monkeypatch.setattr(orchestrator.persona, "closing", lambda: "Goodbye")

    interviewer = Interviewer(
        [_question()],
        feedback_model=object(),
    )
    asyncio.run(interviewer.submit_answer("Partial answer"))

    assert feedback_calls == 0
    assert interviewer.transcript == []
    assert interviewer.next_prompt() == "Can you add the missing detail?"

    asyncio.run(interviewer.submit_answer("Remaining answer"))

    assert feedback_calls == 1
    assert len(interviewer.transcript) == 1
    assert interviewer.transcript[0].feedback is not None
