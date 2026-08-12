from __future__ import annotations

import asyncio

from core.schemas.interview import CandidateProfile
from dialogue import nlg, persona, policy
from dialogue.state import (
    Action,
    FollowUpTurn,
    FollowUpType,
    InterviewState,
    QuestionItem,
    QuestionRecord,
    TurnEvaluation,
)
from evaluation.engine.evaluate import run_evaluation
from evaluation.engine.feedback import generate_feedback
from evaluation.engine.models import EvaluationReport, ModelName


def _profile_tone(profile: CandidateProfile | None) -> tuple[str, str]:
    if profile is None:
        return "mid-level", ""
    signal = profile.cv_analysis.seniority_signal
    seniority = getattr(signal, "value", None) or "mid-level"
    return str(seniority), profile.cv_analysis.professional_summary or ""


class Interviewer:
    def __init__(
        self,
        questions: list[QuestionItem],
        profile: CandidateProfile | None = None,
        eval_model: object | None = None,
        feedback_model: object | str | None = None,
    ) -> None:
        if not questions:
            raise ValueError("Interviewer requires at least one question")
        self.state = InterviewState(questions=questions)
        self._eval_model = eval_model
        self._feedback_model = feedback_model or ModelName.MERCURY_2
        self._profile = profile
        self._seniority, self._summary = _profile_tone(profile)
        self._pending_follow_up: tuple[FollowUpType, str] | None = None
        self._follow_up_turns: list[FollowUpTurn] = []
        self._pending_prompt: str | None = questions[0].question
        self._closing: str | None = None

    @property
    def _current_question(self) -> QuestionItem | None:
        i = self.state.current_question_index
        return self.state.questions[i] if i < len(self.state.questions) else None

    @property
    # final list of (question, ground truth, user answer , question evaluation)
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
            current.question, current.ground_truth, combined, llm=self._eval_model
        )
        scores = {name: result.score for name, result in report.results.items()}
        turn = policy.decide_next_action(scores, self.state.follow_ups_asked_for_current)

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

        feedback = await generate_feedback(report, self._feedback_model)
        report.feedback = feedback
        self._finalize_question(current, combined, report, turn)
        if self.state.finished and self._closing is None:
            self._closing = await asyncio.to_thread(persona.closing)

    def _finalize_question(
        self,
        current: QuestionItem,
        combined: str,
        report: EvaluationReport,
        turn: TurnEvaluation,
    ) -> None:
        self.state.records.append(
            QuestionRecord(
                question=current.question,
                ground_truth=current.ground_truth,
                node_id=current.node_id,
                main_answer=self.state.current_history[0],
                follow_ups=list(self._follow_up_turns),
                combined_answer=combined,
                final_scores=report.results,
                feedback=report.feedback,
            )
        )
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


# async def run_simulation(
#     questions: list[QuestionItem],
#     answers_by_id: dict[str, list[str]],
#     profile: CandidateProfile | None = None,
#     eval_model: object | None = None,
# ) -> list[QuestionRecord]:
#     interviewer = Interviewer(questions, profile, eval_model)
#     while not interviewer.state.finished:
#         idx = interviewer.state.current_question_index
#         item = questions[idx]
#         answers = answers_by_id.get(item.id or str(idx), [])
#         turn_index = interviewer.state.follow_ups_asked_for_current
#         answer = answers[turn_index] if turn_index < len(answers) else "I'm not sure."
#         await interviewer.submit_answer(answer)
#     return interviewer.transcript
