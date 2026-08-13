from __future__ import annotations

from core import (
    CV_ANALYSIS_USER_PREFIX,
    ChatModel,
    CVAnalysis,
    Settings,
    get_settings,
    render_cv_analysis_prompt,
    structured_completion,
)
from logs.logger import get_logger
from parsing.CV.cv_guards import apply_cv_guards

logger = get_logger("cv_analyzer")


def analyze_cv(
    cv_text: str,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> CVAnalysis:
    settings = settings or get_settings()
    if not cv_text.strip():
        msg = "Cannot analyze an empty CV: extraction produced no text."
        raise ValueError(msg)
    logger.info(
        "analyzing CV: chars=%d topics=%s",
        len(cv_text),
        ", ".join(settings.target_topics),
    )
    analysis = structured_completion(
        system=render_cv_analysis_prompt(settings.target_topics),
        user_content=f"{CV_ANALYSIS_USER_PREFIX}\n\n{cv_text}",
        response_model=CVAnalysis,
        call_name="cv_analysis",
        settings=settings,
        chat_model=chat_model,
    )
    return apply_cv_guards(analysis, cv_text)
