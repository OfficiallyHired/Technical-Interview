from __future__ import annotations

from pydantic import BaseModel, Field

from core.schemas.dialogue import InterviewQuestion, InterviewState
from core.schemas.interview import CandidateProfile


class RetrievedQuestionsPayload(BaseModel):
    questions: list[InterviewQuestion] = Field(default_factory=list)
    covered_focus_topics: list[str] = Field(default_factory=list)
    uncovered_focus_topics: list[str] = Field(default_factory=list)


class StartInterviewRequest(BaseModel):
    user_profile: CandidateProfile
    retrieved_questions: RetrievedQuestionsPayload
    user_name: str = ""


class StartInterviewResponse(BaseModel):
    welcome: str
    next_question: str
    total_questions: int
    state: InterviewState


class TurnRequest(BaseModel):
    state: InterviewState
    answer: str
    turn_index: int | None = None


class TurnResponse(BaseModel):
    next_question: str | None
    is_follow_up: bool
    question_index: int
    total_questions: int
    interview_finished: bool
    closing: str | None
    turn_index: int
    state: InterviewState


class FinalizeRequest(BaseModel):
    state: InterviewState


__all__ = [
    "FinalizeRequest",
    "RetrievedQuestionsPayload",
    "StartInterviewRequest",
    "StartInterviewResponse",
    "TurnRequest",
    "TurnResponse",
]
