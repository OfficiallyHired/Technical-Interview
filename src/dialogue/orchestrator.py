from __future__ import annotations

import asyncio

from core.schemas.dialogue import (
    Action,
    FollowUpTurn,
    FollowUpType,
    InterviewState,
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
from core.schemas.retrieval import RetrievedQuestion
from dialogue import nlg, persona, policy
from evaluation.evaluate import run_evaluation
from report.feedback import generate_feedback


def _profile_tone(profile: CandidateProfile | None) -> tuple[str, str]:
    if profile is None:
        return "mid-level", ""
    signal = profile.cv_analysis.seniority_signal
    seniority = getattr(signal, "value", None) or "mid-level"
    return str(seniority), profile.cv_analysis.professional_summary or ""


def _node_id(question: RetrievedQuestion) -> str | None:
    """RetrievedQuestion has no node_id; the record's node_id is its topic."""
    if question.primary_topic:
        return question.primary_topic
    return question.matched_focus_topics[0] if question.matched_focus_topics else None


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
        questions: list[RetrievedQuestion],
        profile: CandidateProfile | None = None,
        eval_model: object | None = None,
        feedback_model: object | str | None = None,
    ) -> None:
        if not questions:
            raise ValueError("Interviewer requires at least one question")
        self.state = InterviewState(questions=questions)
        self._eval_model = eval_model
        self._feedback_model = feedback_model or ModelName.INCEPTION_MERCURY_2
        self._profile = profile
        self._seniority, self._summary = _profile_tone(profile)
        self._pending_follow_up: tuple[FollowUpType, str] | None = None
        self._follow_up_turns: list[FollowUpTurn] = []
        self._pending_prompt: str | None = questions[0].question
        self._closing: str | None = None
        # Feedback is computed off the hot path: one background task per finished
        # question, all awaited together at the very end of the interview.
        self._feedback_tasks: list[tuple[QuestionRecord, asyncio.Task]] = []

    @property
    def _current_question(self) -> RetrievedQuestion | None:
        i = self.state.current_question_index
        return self.state.questions[i] if i < len(self.state.questions) else None

    @property
    # final list of (question, ground truth, user answer, question evaluation)
    def transcript(self) -> list[QuestionRecord]:
        return self.state.records

    @property
    def closing(self) -> str | None:
        return self._closing

    def welcome(self) -> str:
        return persona.welcome(self._profile)

    def next_prompt(self) -> str | None:
        return self._pending_prompt

    async def submit_answer(self, answer: str) -> None:
        current = self._current_question
        if current is None or self.state.finished:
            raise RuntimeError("Interview is already finished")

        self.state.current_history.append(answer)
        combined = " ".join(self.state.current_history)

        report = await run_evaluation(
            current.question, current.answer, combined, llm=self._eval_model
        )
        scores = {name: result.score for name, result in report.results.items()}
        turn = policy.decide_next_action(
            scores, self.state.follow_ups_asked_for_current
        )

        if self._pending_follow_up is not None:
            ftype, fquestion = self._pending_follow_up
            self._follow_up_turns.append(
                FollowUpTurn(
                    follow_up_type=ftype,
                    question=fquestion,
                    answer=answer,
                    evaluation=turn,
                )
            )
            self._pending_follow_up = None

        if turn.action == Action.ASK_FOLLOW_UP and turn.follow_up_type is not None:
            follow_up_question = await asyncio.to_thread(
                nlg.generate_follow_up,
                turn.follow_up_type,
                current.question,
                self.state.current_history,
                self._seniority,
                self._summary,
            )
            self.state.follow_ups_asked_for_current += 1
            self._pending_follow_up = (turn.follow_up_type, follow_up_question)
            self._pending_prompt = follow_up_question
            return

        record = self._finalize_question(current, combined, report, turn)
        # Non-blocking: feedback for this question computes while the interview
        # continues. Collected at the end so it never gates the next question.
        self._feedback_tasks.append(
            (
                record,
                asyncio.create_task(generate_feedback(report, self._feedback_model)),
            )
        )

        if self.state.finished:
            await self._collect_feedback()
            if self._closing is None:
                self._closing = await asyncio.to_thread(persona.closing)

    def _finalize_question(
        self,
        current: RetrievedQuestion,
        combined: str,
        report: EvaluationReport,
        turn: TurnEvaluation,
    ) -> QuestionRecord:
        record = QuestionRecord(
            question=current.question,
            ground_truth=current.answer,
            node_id=_node_id(current),
            main_answer=self.state.current_history[0],
            follow_ups=list(self._follow_up_turns),
            combined_answer=combined,
            final_scores=report.results,
            feedback=_pending_feedback(),  # replaced by _collect_feedback at interview end
        )
        self.state.records.append(record)
        self.state.current_question_index += 1
        self.state.current_history = []
        self.state.follow_ups_asked_for_current = 0
        self._follow_up_turns = []
        self._pending_follow_up = None

        nxt = self._current_question
        if nxt is None:
            self.state.finished = True
            self._pending_prompt = None
        else:
            transition = persona.transition_line(
                turn.reason, self.state.current_question_index
            )
            self._pending_prompt = f"{transition}\n\n{nxt.question}"
        return record

    async def _collect_feedback(self) -> None:
        """Await every backgrounded feedback task and attach it to its record."""
        if not self._feedback_tasks:
            return
        results = await asyncio.gather(
            *(task for _, task in self._feedback_tasks), return_exceptions=True
        )
        for (record, _), feedback in zip(self._feedback_tasks, results, strict=True):
            if isinstance(feedback, EvaluationFeedback):
                record.feedback = feedback
            # A hard failure leaves feedback=None; per-criterion failures are already
            # captured inside EvaluationFeedback as "unavailable".
        self._feedback_tasks = []
