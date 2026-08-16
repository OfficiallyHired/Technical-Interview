"""API 2 -- Start Interview, and API 3 -- Interview Finalization.

API 2 takes the payload API 1 delivered to the webhook and returns the initial data
the frontend needs to open the interview. API 3 takes the finished interview state and
produces the comprehensive report (interview narrative + dialogue output).
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from core import LLMGatewayError
from core.schemas.api import (
    FinalizeRequest,
    StartInterviewRequest,
    StartInterviewResponse,
    TurnRequest,
    TurnResponse,
)
from core.schemas.constants import REPO_ROOT
from core.schemas.dialogue import QuestionRecord
from dialogue.orchestrator import Interviewer, attach_feedback
from logs.logger import get_logger
from report.narrative import summarize_interview

logger = get_logger("api.interview")

router = APIRouter(prefix="/api/v1/interview", tags=["interview"])

_REPORT_DIR = REPO_ROOT / "data" / "reports" / "final_reports"


def _question_overall(record: QuestionRecord) -> float:
    scores = [result.score for result in record.evaluation.values()]
    return sum(scores) / len(scores) if scores else 0.0


def _public_record(record: QuestionRecord) -> dict[str, Any]:
    return {
        "question": record.question,
        "ground_truth": record.ground_truth,
        "node_id": record.node_id,
        "answer": record.answer,
        "follow_ups": [
            {
                "follow_up_type": follow_up.follow_up_type.value,
                "question": follow_up.question,
                "answer": follow_up.answer,
                "evaluation": {
                    "scores": {
                        criterion: {"score": score}
                        for criterion, score in follow_up.evaluation.scores.items()
                    },
                    "overall_score": follow_up.evaluation.overall,
                },
            }
            for follow_up in record.follow_ups
        ],
        "evaluation": {
            "scores": {
                criterion: {"score": result.score}
                for criterion, result in record.evaluation.items()
            },
            "overall_score": round(_question_overall(record), 3),
        },
        "feedback": {
            criterion: {
                "summary": item.summary,
                "improvement_actions": list(item.improvement_actions),
            }
            for criterion, item in (
                ("clarity", record.feedback.clarity),
                ("coherence", record.feedback.coherence),
                ("depth", record.feedback.depth),
            )
        },
    }


@router.post("/start", response_model=StartInterviewResponse)
async def start_interview(request: StartInterviewRequest) -> StartInterviewResponse:
    questions = request.retrieved_questions.questions
    if not questions:
        raise HTTPException(status_code=400, detail="No questions to interview with.")

    interviewer = Interviewer(
        questions, profile=request.user_profile, user_name=request.user_name
    )
    try:
        welcome = await run_in_threadpool(interviewer.welcome)
    except Exception as exc:  # noqa: BLE001
        logger.warning("welcome generation failed, using fallback: %s", exc)
        greeting = f"Welcome, {request.user_name}" if request.user_name else "Welcome"
        welcome = f"{greeting}. Let's begin the interview whenever you're ready."

    return StartInterviewResponse(
        welcome=welcome,
        next_question=interviewer.next_prompt() or questions[0].text,
        total_questions=len(questions),
        state=interviewer.state,
    )


@router.post("/turn", response_model=TurnResponse)
async def interview_turn(request: TurnRequest) -> TurnResponse:
    state = request.state
    if state.finished:
        raise HTTPException(status_code=409, detail="Interview is already finished.")
    if request.turn_index is not None and request.turn_index != state.turn_index:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Stale turn: expected turn_index {state.turn_index}, "
                f"got {request.turn_index}."
            ),
        )
    if not request.answer.strip():
        raise HTTPException(status_code=422, detail="Answer must not be empty.")

    interviewer = Interviewer.from_state(state)
    try:
        await interviewer.submit_answer(request.answer)
    except LLMGatewayError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    new_state = interviewer.state
    return TurnResponse(
        next_question=new_state.pending_prompt,
        is_follow_up=new_state.pending_follow_up is not None,
        question_index=new_state.current_question_index,
        total_questions=len(new_state.questions),
        interview_finished=new_state.finished,
        closing=new_state.closing,
        turn_index=new_state.turn_index,
        state=new_state,
    )


@router.post("/finalize")
async def finalize_interview(request: FinalizeRequest) -> dict[str, Any]:
    records = request.state.records
    if not records:
        raise HTTPException(status_code=400, detail="Transcript is empty.")

    try:
        await attach_feedback(records)
    except LLMGatewayError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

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
        "narrative": narrative.model_dump(mode="json"),
        "transcript": [record.model_dump(mode="json") for record in records],
    }

    # The archive keeps the full transcript -- claim-level `details`, score `reasoning`
    # and `combined_answer` are the audit trail behind every number.
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _REPORT_DIR / f"{report['report_id']}.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("final report saved: %s", out_path)

    return {**report, "transcript": [_public_record(record) for record in records]}
