from __future__ import annotations

from pydantic import BaseModel

from core.llm import structured_completion
from core.prompts import FOLLOWUP_INSTRUCTIONS, NLG_SYSTEM_PROMPT
from core.schemas.dialogue import FollowUpType


class GeneratedFollowUp(BaseModel):
    question: str


def generate_follow_up(
    follow_up_type: FollowUpType,
    main_question: str,
    history: list[str],
    seniority: str,
    summary: str,
) -> str:
    transcript = "\n".join(f"- {turn}" for turn in history)
    result = structured_completion(
        system=NLG_SYSTEM_PROMPT.format(
            instruction=FOLLOWUP_INSTRUCTIONS[follow_up_type],
            seniority=seniority,
            summary=summary or "(no background provided)",
        ),
        user_content=f"Main question:\n{main_question}\n\nConversation so far:\n{transcript}",
        response_model=GeneratedFollowUp,
        call_name="nlg_follow_up",
    )
    return result.question
