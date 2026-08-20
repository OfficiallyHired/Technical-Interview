from __future__ import annotations

import asyncio
from collections.abc import Sequence

from core.schemas.dialogue import (
    Action,
    FollowUpTurn,
    InterviewQuestion,
    InterviewState,
    PendingFollowUp,
    QuestionRecord,
    TurnEvaluation,
)
from core.schemas.evaluation_models import (
    CriterionFeedback,
    EvaluationFeedback,
    EvaluationReport,
    ModelName,
)
from core.schemas.interview import CandidateProfile
from dialogue import nlg, persona, policy
from evaluation.evaluate import run_evaluation
from report.feedback import generate_feedback


def _profile_tone(profile: CandidateProfile | None) -> tuple[str, str]:
    if profile is None:
        return "mid-level", ""
    signal = profile.cv_analysis.seniority_signal
    seniority = getattr(signal, "value", None) or "mid-level"
    return str(seniority), profile.cv_analysis.professional_summary or ""


def _pending_feedback() -> EvaluationFeedback:
    """Required-but-not-yet-computed placeholder; _collect_feedback replaces it at the
    end of the interview once the background feedback task resolves."""
    pending = CriterionFeedback(
        status="unavailable", summary="Feedback is being generated."
    )
    return EvaluationFeedback(clarity=pending, coherence=pending, depth=pending)


class Interviewer:
    def __init__(
        self,
        questions: Sequence[InterviewQuestion],
        profile: CandidateProfile | None = None,
        eval_model: object | None = None,
        feedback_model: object | str | None = None,
        user_name: str = "",
    ) -> None:
        if not questions:
            raise ValueError("Interviewer requires at least one question")
        seniority, summary = _profile_tone(profile)
        self.state = InterviewState(
            questions=list(questions),
            pending_prompt=questions[0].text,
            seniority=seniority,
            summary=summary,
            user_name=user_name,
        )
        self._eval_model = eval_model
        self._feedback_model = feedback_model or ModelName.INCEPTION_MERCURY_2
        self._profile = profile

    @classmethod
    def from_state(
        cls,
        state: InterviewState,
        *,
        profile: CandidateProfile | None = None,
        eval_model: object | None = None,
        feedback_model: object | str | None = None,
    ) -> Interviewer:
        """Resume an interview from a previously serialised state.

        The counterpart to ``__init__``: the caller owns the state between turns, so the
        service itself holds nothing.
        """
        interviewer = cls.__new__(cls)
        interviewer.state = state
        interviewer._eval_model = eval_model
        interviewer._feedback_model = feedback_model or ModelName.INCEPTION_MERCURY_2
        interviewer._profile = profile
        return interviewer

    @property
    def _current_question(self) -> InterviewQuestion | None:
        i = self.state.current_question_index
        return self.state.questions[i] if i < len(self.state.questions) else None

    @property
    # final list of (question, ground truth, user answer, question evaluation)
    def transcript(self) -> list[QuestionRecord]:
        return self.state.records

    @property
    def closing(self) -> str | None:
        return self.state.closing

    def welcome(self) -> str:
        return persona.welcome(self._profile, self.state.user_name)

    def next_prompt(self) -> str | None:
        return self.state.pending_prompt

    async def submit_answer(self, answer: str) -> None:
        current = self._current_question
        if current is None or self.state.finished:
            raise RuntimeError("Interview is already finished")

        self.state.current_history.append(answer)
        # Blank line, not a bare space. This separator is what lets every
        # criterion -- rubric included -- score the accumulated answer: the
        # evaluator reads distinct paragraphs instead of one run-on blob, which
        # is both what atomic-claim decomposition needs and what keeps a strong
        # opening answer from being erased by a short final follow-up.
        combined = "\n\n".join(self.state.current_history)

        report = await run_evaluation(
            current.text, current.ground_truth, combined, llm=self._eval_model
        )
        scores = {name: result.score for name, result in report.results.items()}
        turn = policy.decide_next_action(
            scores, self.state.follow_ups_asked_for_current
        )

        if self.state.pending_follow_up is not None:
            pending = self.state.pending_follow_up
            self.state.follow_up_turns.append(
                FollowUpTurn(
                    follow_up_type=pending.follow_up_type,
                    question=pending.question,
                    answer=answer,
                    evaluation=turn,
                )
            )
            self.state.pending_follow_up = None

        if turn.action == Action.ASK_FOLLOW_UP and turn.follow_up_type is not None:
            follow_up_question = await asyncio.to_thread(
                nlg.generate_follow_up,
                turn.follow_up_type,
                current.text,
                self.state.current_history,
                self.state.seniority,
                self.state.summary,
            )
            self.state.follow_ups_asked_for_current += 1
            self.state.pending_follow_up = PendingFollowUp(
                follow_up_type=turn.follow_up_type, question=follow_up_question
            )
            self.state.pending_prompt = follow_up_question
            self.state.turn_index += 1
            return

        # Feedback is NOT generated here: a turn is one HTTP request, so a background
        # task could not survive to the next one. It is batched at finalize instead,
        # which also keeps the hot path one LLM call shorter.
        self._finalize_question(current, combined, report, turn)

        if self.state.finished and self.state.closing is None:
            self.state.closing = await asyncio.to_thread(
                persona.closing, self.state.user_name
            )
        self.state.turn_index += 1

    def _finalize_question(
        self,
        current: InterviewQuestion,
        combined: str,
        report: EvaluationReport,
        turn: TurnEvaluation,
    ) -> QuestionRecord:
        record = QuestionRecord(
            question=current.text,
            ground_truth=current.ground_truth,
            node_id=current.node_id,
            answer=self.state.current_history[0],
            follow_ups=list(self.state.follow_up_turns),
            combined_answer=combined,
            evaluation=report.results,
            feedback=_pending_feedback(),
        )
        self.state.records.append(record)
        self.state.current_question_index += 1
        self.state.current_history = []
        self.state.follow_ups_asked_for_current = 0
        self.state.follow_up_turns = []
        self.state.pending_follow_up = None

        nxt = self._current_question
        if nxt is None:
            self.state.finished = True
            self.state.pending_prompt = None
        else:
            transition = persona.transition_line(
                turn.reason, self.state.current_question_index
            )
            self.state.pending_prompt = f"{transition}\n\n{nxt.text}"
        return record


async def attach_feedback(
    records: list[QuestionRecord], feedback_model: object | str | None = None
) -> None:
    """Replace the `_pending_feedback()` placeholders with real feedback, in place.

    Called once at finalize: every record's feedback is generated concurrently. A record
    whose generation fails keeps its placeholder rather than failing the whole report.
    """
    if not records:
        return
    model = feedback_model or ModelName.INCEPTION_MERCURY_2
    reports = [
        EvaluationReport(
            question=record.question,
            ground_truth=record.ground_truth,
            answer=record.combined_answer,
            results=record.evaluation,
        )
        for record in records
    ]
    results = await asyncio.gather(
        *(generate_feedback(report, model) for report in reports),
        return_exceptions=True,
    )
    for record, feedback in zip(records, results, strict=True):
        if isinstance(feedback, EvaluationFeedback):
            record.feedback = feedback
        # Per-criterion failures are already captured inside EvaluationFeedback as
        # "unavailable"; a hard failure leaves the pending placeholder in place.
