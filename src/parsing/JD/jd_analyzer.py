from __future__ import annotations

from core.config import Settings, get_settings
from core.llm import ChatModel, structured_completion
from core.prompts import JD_ANALYSIS_SYSTEM_PROMPT, JD_ANALYSIS_USER_PREFIX
from core.schemas import JDRequirements
from logs.logger import get_logger

logger = get_logger("jd_analyzer")


def analyze_jd(
    jd_text: str,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> JDRequirements:
    settings = settings or get_settings()
    if not jd_text.strip():
        msg = "Cannot analyze an empty job description."
        raise ValueError(msg)
    logger.info("analyzing JD: chars=%d", len(jd_text))
    return structured_completion(
        system=JD_ANALYSIS_SYSTEM_PROMPT,
        user_content=f"{JD_ANALYSIS_USER_PREFIX}\n\n{jd_text}",
        response_model=JDRequirements,
        call_name="jd_analysis",
        settings=settings,
        chat_model=chat_model,
    )
