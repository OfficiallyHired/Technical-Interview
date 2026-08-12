"""Dialogue State Tracking (DST) schemas for the interview orchestrator.

Pure Pydantic data models and enums -- no logic, no LLM, no I/O. Everything the
orchestrator mutates during an interview lives here so state is inspectable and
serialisable at any point.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from evaluation.engine.models import ClaimBasedScore, EvaluationFeedback, RubricScore


class FollowUpType(str, Enum):
    ADDITIONAL_FACTS = "ADDITIONAL_FACTS"  # targets completeness
    CLARIFICATION = "CLARIFICATION"  # targets clarity
    MODIFICATION_OF_CONDITIONS = "MODIFICATION_OF_CONDITIONS"  # targets depth
    CORRECTION = "CORRECTION"  # targets correctness


class Action(str, Enum):
    MOVE_TO_NEXT_QUESTION = "MOVE_TO_NEXT_QUESTION"
    ASK_FOLLOW_UP = "ASK_FOLLOW_UP"


class QuestionItem(BaseModel):
    question: str
    ground_truth: str
    node_id: str | None = None
    id: str | None = None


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


class QuestionRecord(BaseModel):
    question: str
    ground_truth: str
    node_id: str | None
    main_answer: str
    follow_ups: list[FollowUpTurn] = Field(default_factory=list)
    combined_answer: str
    final_scores: dict[str, RubricScore | ClaimBasedScore]
    feedback: EvaluationFeedback | None = None


class InterviewState(BaseModel):
    questions: list[QuestionItem]
    current_question_index: int = 0
    current_history: list[str] = Field(default_factory=list)
    follow_ups_asked_for_current: int = 0
    records: list[QuestionRecord] = Field(default_factory=list)
    finished: bool = False
