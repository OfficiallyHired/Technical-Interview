"""API 2 -- Start Interview, and API 3 -- Interview Finalization.

API 2 takes the payload API 1 delivered to the webhook and returns the initial data
the frontend needs to open the interview. API 3 takes the finished transcript and
produces the comprehensive report (interview narrative + dialogue output).
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from core import LLMGatewayError
from core.schemas.constants import REPO_ROOT
from core.schemas.dialogue import QuestionRecord
from core.schemas.interview import CandidateProfile
from core.schemas.retrieval import RetrievedQuestion
from dialogue.orchestrator import Interviewer
from logs.logger import get_logger
from report.narrative import summarize_interview

logger = get_logger("api.interview")

router = APIRouter(prefix="/api/v1/interview", tags=["interview"])

_REPORT_DIR = REPO_ROOT / "data" / "reports" / "final_reports"


class RetrievedQuestionsPayload(BaseModel):
    questions: list[RetrievedQuestion] = Field(default_factory=list)
    covered_focus_topics: list[str] = Field(default_factory=list)
    uncovered_focus_topics: list[str] = Field(default_factory=list)


class StartInterviewRequest(BaseModel):
    """Exactly the shape API 1 delivered to the webhook."""

    user_profile: CandidateProfile
    retrieved_questions: RetrievedQuestionsPayload


class StartInterviewResponse(BaseModel):
    welcome: str
    first_question: str | None
    num_questions: int
    questions: list[RetrievedQuestion]


class FinalizeRequest(BaseModel):
    transcript: list[QuestionRecord]


def _question_overall(record: QuestionRecord) -> float:
    scores = [result.score for result in record.final_scores.values()]
    return sum(scores) / len(scores) if scores else 0.0


@router.post("/start", response_model=StartInterviewResponse)
async def start_interview(request: StartInterviewRequest) -> StartInterviewResponse:
    questions = request.retrieved_questions.questions
    if not questions:
        raise HTTPException(status_code=400, detail="No questions to interview with.")

    interviewer = Interviewer(questions, profile=request.user_profile)
    try:
        welcome = await run_in_threadpool(interviewer.welcome)
    except Exception as exc:  # noqa: BLE001 -- welcome is cosmetic; never block start on it
        logger.warning("welcome generation failed, using fallback: %s", exc)
        welcome = "Welcome. Let's begin the interview whenever you're ready."

    return StartInterviewResponse(
        welcome=welcome,
        first_question=interviewer.next_prompt(),
        num_questions=len(questions),
        questions=questions,
    )


@router.post("/finalize")
async def finalize_interview(request: FinalizeRequest) -> dict[str, Any]:
    records = request.transcript
    if not records:
        raise HTTPException(status_code=400, detail="Transcript is empty.")

    try:
        narrative = await run_in_threadpool(summarize_interview, records)
    except LLMGatewayError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    per_question = [round(_question_overall(record), 3) for record in records]
    report: dict[str, Any] = {
        "report_id": uuid.uuid4().hex,
        "generated_at": datetime.now(UTC).isoformat(),
        "overall": round(sum(per_question) / len(per_question), 3)
        if per_question
        else 0.0,
        "per_question_overall": per_question,
        "narrative": narrative.model_dump(mode="json"),
        "transcript": [record.model_dump(mode="json") for record in records],
    }

    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _REPORT_DIR / f"{report['report_id']}.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("final report saved: %s", out_path)
    return report
