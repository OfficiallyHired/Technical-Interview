"""Post-interview narrative: strengths / gaps / recommendations synthesised from the
whole scored transcript (per-question scores + feedback), not from the CV-vs-JD table.
"""

from __future__ import annotations

from core import (
    ChatModel,
    NarrativeResponse,
    Settings,
    get_settings,
    structured_completion,
)
from core.prompts import (
    INTERVIEW_NARRATIVE_SYSTEM_PROMPT,
    INTERVIEW_NARRATIVE_USER_PREFIX,
)
from core.schemas.dialogue import QuestionRecord
from logs.logger import get_logger

logger = get_logger("narrative")

_CRITERIA = ("correctness", "completeness", "clarity", "coherence", "depth")
_FEEDBACK_CRITERIA = ("clarity", "coherence", "depth")


def _render_question(index: int, record: QuestionRecord) -> str:
    lines = [f"Q{index}. {record.question}", f"   Answer: {record.combined_answer}"]
    score_bits = [
        f"{criterion} {record.final_scores[criterion].score:.1f}/5"
        for criterion in _CRITERIA
        if criterion in record.final_scores
    ]
    if score_bits:
        lines.append("   Scores: " + ", ".join(score_bits))
    if record.feedback is not None:
        for criterion in _FEEDBACK_CRITERIA:
            item = getattr(record.feedback, criterion)
            if item.status == "available":
                lines.append(f"   {criterion} feedback: {item.summary}")
    return "\n".join(lines)


def render_transcript(records: list[QuestionRecord]) -> str:
    return "\n\n".join(_render_question(i, r) for i, r in enumerate(records, start=1))


def summarize_interview(
    records: list[QuestionRecord],
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> NarrativeResponse:
    """Turn a finished interview transcript into strengths/gaps/recommendations.

    The scores are authoritative; the LLM only explains them (see the prompt). It
    never sees or produces a total score.
    """
    settings = settings or get_settings()
    if not records:
        logger.warning("empty transcript; skipping the interview narrative call")
        return NarrativeResponse()
    logger.info("summarising interview transcript: questions=%d", len(records))
    rendered = render_transcript(records)
    return structured_completion(
        system=INTERVIEW_NARRATIVE_SYSTEM_PROMPT,
        user_content=f"{INTERVIEW_NARRATIVE_USER_PREFIX}\n\n{rendered}",
        response_model=NarrativeResponse,
        call_name="interview_narrative",
        settings=settings,
        chat_model=chat_model,
    )


__all__ = ["render_transcript", "summarize_interview"]
