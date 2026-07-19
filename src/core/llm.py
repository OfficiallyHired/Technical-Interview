from __future__ import annotations

import time
from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from core import Settings, get_settings
from logs.logger import get_logger

logger = get_logger("llm")

T = TypeVar("T", bound=BaseModel)

UserContent = str | list[dict[str, Any]]

ChatModel = BaseChatModel


class LLMGatewayError(RuntimeError):
    """Base class for every gateway failure."""


class UnsupportedProviderError(LLMGatewayError):
    """``settings.llm_provider`` names a provider this gateway cannot build."""


class UnsupportedCapabilityError(LLMGatewayError):
    """The active provider cannot serve the request (e.g. no vision support)."""


_SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"google_genai", "openai"})
_VISION_PROVIDERS: frozenset[str] = frozenset({"google_genai", "openai"})


def _provider_kwargs(settings: Settings) -> dict[str, Any]:
    if settings.llm_provider == "google_genai":
        return {
            "api_key": settings.gemini_api_key,
            "temperature": settings.temperature,
            "max_retries": 0,
        }
    if settings.llm_provider == "openai":
        return {
            "base_url": settings.llm_base_url,
            "api_key": "local",
            "temperature": settings.temperature,
            "max_retries": 0,
        }
    return {"temperature": settings.temperature}


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Construct the chat model named by ``settings``."""
    settings = settings or get_settings()
    provider = settings.llm_provider
    if provider not in _SUPPORTED_PROVIDERS:
        msg = (
            f"llm_provider={provider!r} is not implemented. Supported: "
            f"{sorted(_SUPPORTED_PROVIDERS)}. To add one, install its LangChain "
            f"package and extend _SUPPORTED_PROVIDERS and _provider_kwargs in "
            f"{__name__}."
        )
        raise UnsupportedProviderError(msg)
    return init_chat_model(
        model=settings.llm_model,
        model_provider=provider,
        **_provider_kwargs(settings),
    )


def _is_multimodal(user_content: UserContent) -> bool:
    if isinstance(user_content, str):
        return False
    return any(part.get("type") != "text" for part in user_content)


def _content_length(user_content: UserContent) -> int:
    if isinstance(user_content, str):
        return len(user_content)
    return sum(len(p.get("text", "")) for p in user_content if p.get("type") == "text")


def structured_completion(
    *,
    system: str,
    user_content: UserContent,
    response_model: type[T],
    call_name: str,
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
) -> T:
    settings = settings or get_settings()

    if _is_multimodal(user_content) and settings.llm_provider not in _VISION_PROVIDERS:
        msg = (
            f"Provider {settings.llm_provider!r} has no vision support, but "
            f"{call_name!r} passed multimodal content. Use a vision-capable "
            f"provider or extract the text first."
        )
        raise UnsupportedCapabilityError(msg)

    chat = chat_model if chat_model is not None else build_chat_model(settings)
    structured = chat.with_structured_output(response_model, include_raw=True)

    content: str | list[str | dict[Any, Any]]
    if isinstance(user_content, str):
        content = user_content
    else:
        content = list(user_content)

    messages: list[BaseMessage] = [
        SystemMessage(content=system),
        HumanMessage(content=content),
    ]
    logger.debug("call=%s prompt=%r", call_name, user_content)

    started = time.perf_counter()
    last_error: BaseException | None = None

    for attempt in range(1, settings.max_retries + 1):
        try:
            result: Any = structured.invoke(messages)
        except Exception as exc:
            last_error = exc
            logger.warning(
                "call=%s attempt=%d/%d provider error: %s",
                call_name,
                attempt,
                settings.max_retries,
                exc,
            )
            _backoff(settings, attempt)
            continue

        parsed = result.get("parsed")
        parsing_error = result.get("parsing_error")
        if parsed is not None and parsing_error is None:
            logger.info(
                "call=%s model=%s attempts=%d latency=%.2fs chars=%d",
                call_name,
                settings.llm_model,
                attempt,
                time.perf_counter() - started,
                _content_length(user_content),
            )
            return parsed

        last_error = parsing_error
        logger.warning(
            "call=%s attempt=%d/%d schema violation: %s",
            call_name,
            attempt,
            settings.max_retries,
            parsing_error,
        )

        raw = result.get("raw")
        if isinstance(raw, BaseMessage):
            messages.append(raw)
        messages.append(
            HumanMessage(
                content=(
                    "Your previous response failed schema validation:\n"
                    f"{parsing_error}\n\n"
                    "Return a corrected response matching the schema exactly. "
                    "Do not include commentary."
                )
            )
        )
        _backoff(settings, attempt)

    msg = (
        f"call={call_name!r} failed after {settings.max_retries} attempts "
        f"(model={settings.llm_model!r}, provider={settings.llm_provider!r}). "
        f"Last error: {last_error}"
    )
    raise LLMGatewayError(msg) from last_error


def _backoff(settings: Settings, attempt: int) -> None:
    """Exponential backoff, skipped after the final attempt."""
    if attempt >= settings.max_retries:
        return
    time.sleep(settings.retry_base_delay * (2 ** (attempt - 1)))
