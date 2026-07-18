from __future__ import annotations

import hashlib
from collections import OrderedDict

from core.config import Settings, get_settings
from core.llm import ChatModel, structured_completion
from core.prompts import JD_ANALYSIS_SYSTEM_PROMPT, JD_ANALYSIS_USER_PREFIX
from core.schemas import JDRequirements
from logs.logger import get_logger

logger = get_logger("jd_analyzer")

_CACHE_MAX_ENTRIES = 32

_cache: OrderedDict[str, JDRequirements] = OrderedDict()


def _cache_key(jd_text: str) -> str:
    normalized = " ".join(jd_text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def clear_jd_cache() -> None:
    """Empty the cache. For tests, and for callers that want a cold analysis."""
    _cache.clear()


def analyze_jd(
    jd_text: str,
    settings: Settings | None = None,
    chat_model: ChatModel | None = None,
) -> JDRequirements:
    settings = settings or get_settings()

    if not jd_text.strip():
        msg = "Cannot analyze an empty job description."
        raise ValueError(msg)

    key = _cache_key(jd_text)
    cached = _cache.get(key)
    if cached is not None:
        _cache.move_to_end(key)
        logger.info("JD analysis cache hit: key=%s", key[:12])
        return cached.model_copy(deep=True)

    logger.info("analyzing JD: chars=%d key=%s", len(jd_text), key[:12])
    requirements = structured_completion(
        system=JD_ANALYSIS_SYSTEM_PROMPT,
        user_content=f"{JD_ANALYSIS_USER_PREFIX}\n\n{jd_text}",
        response_model=JDRequirements,
        call_name="jd_analysis",
        settings=settings,
        chat_model=chat_model,
    )

    _cache[key] = requirements
    if len(_cache) > _CACHE_MAX_ENTRIES:
        _cache.popitem(last=False)

    return requirements.model_copy(deep=True)
