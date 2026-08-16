"""Dialogue State Tracking (DST) schemas for the interview orchestrator.

Pure Pydantic data models and enums -- no logic, no LLM, no I/O. Everything the
orchestrator mutates during an interview lives here so state is inspectable and
serialisable at any point.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from core.schemas.evaluation_models import (
    ClaimBasedScore,
    EvaluationFeedback,
    RubricScore,
)


class FollowUpType(str, Enum):
    ADDITIONAL_FACTS = "ADDITIONAL_FACTS"  # targets completeness
    CLARIFICATION = "CLARIFICATION"  # targets clarity
    MODIFICATION_OF_CONDITIONS = "MODIFICATION_OF_CONDITIONS"  # targets depth
    CORRECTION = "CORRECTION"  # targets correctness


class Action(str, Enum):
    MOVE_TO_NEXT_QUESTION = "MOVE_TO_NEXT_QUESTION"
    ASK_FOLLOW_UP = "ASK_FOLLOW_UP"


class TurnEvaluation(BaseModel):
    scores: dict[str, float]
    overall: float
    action: Action
    follow_up_type: FollowUpType | None = None
    reason: str


class FollowUpTurn(BaseModel):
    follow_up_type: FollowUpType
    question: str
    answer: str
    evaluation: TurnEvaluation


class PendingFollowUp(BaseModel):
    follow_up_type: FollowUpType
    question: str


class InterviewQuestion(BaseModel):
    id: str
    text: str
    ground_truth: str
    node_id: str | None = None


class QuestionRecord(BaseModel):
    question: str
    ground_truth: str
    node_id: str | None = None
    answer: str
    follow_ups: list[FollowUpTurn] = Field(default_factory=list)
    combined_answer: str
    evaluation: dict[str, RubricScore | ClaimBasedScore]
    feedback: EvaluationFeedback


class InterviewState(BaseModel):
    questions: list[InterviewQuestion]
    current_question_index: int = 0
    current_history: list[str] = Field(default_factory=list)
    follow_ups_asked_for_current: int = 0
    records: list[QuestionRecord] = Field(default_factory=list)
    finished: bool = False
    pending_follow_up: PendingFollowUp | None = None
    follow_up_turns: list[FollowUpTurn] = Field(default_factory=list)
    pending_prompt: str | None = None
    closing: str | None = None
    turn_index: int = 0
    seniority: str = "mid-level"
    summary: str = ""
    user_name: str = ""
