from __future__ import annotations

import os
import time
from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from core import Settings, get_settings
from core.schemas.constants import REPO_ROOT, SUPPORTED_PROVIDERS
from core.schemas.evaluation_models import ModelName
from logs.logger import get_logger

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

logger = get_logger("llm")

# Load repo-root .env so the Inception/OpenRouter/Google keys resolve() reads are present.
_ENV_PATH = REPO_ROOT / ".env"
if load_dotenv is not None and _ENV_PATH.exists():
    load_dotenv(_ENV_PATH)

T = TypeVar("T", bound=BaseModel)

UserContent = str | list[dict[str, Any]]

ChatModel = BaseChatModel


class LLMGatewayError(RuntimeError):
    pass


class UnsupportedProviderError(LLMGatewayError):
    pass


class UnsupportedCapabilityError(LLMGatewayError):
    pass


def _provider_kwargs(
    provider: str, base_url: str, settings: Settings
) -> dict[str, Any]:
    if provider == "google_genai":
        return {
            "api_key": settings.gemini_api_key,
            "temperature": settings.temperature,
            "max_retries": 0,
        }
    if provider == "openai":
        return {
            "base_url": base_url,
            "api_key": "local",
            "temperature": settings.temperature,
            "max_retries": 0,
        }
    return {"temperature": settings.temperature}


def _build_model(
    provider: str, model: str, base_url: str, settings: Settings
) -> BaseChatModel:
    if provider == "inception":
        # Inception (e.g. mercury-2) is an OpenAI-compatible endpoint with its own key,
        # built through resolve_llm rather than init_chat_model.
        return resolve_llm(model, temperature=settings.temperature)
    if provider not in SUPPORTED_PROVIDERS:
        msg = (
            f"llm_provider={provider!r} is not implemented. Supported: "
            f"{sorted(SUPPORTED_PROVIDERS)} plus 'inception'. To add one, install its "
            f"LangChain package and extend _provider_kwargs in {__name__}."
        )
        raise UnsupportedProviderError(msg)
    return init_chat_model(
        model=model,
        model_provider=provider,
        **_provider_kwargs(provider, base_url, settings),
    )


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    return _build_model(
        settings.llm_provider, settings.llm_model, settings.llm_base_url, settings
    )


def build_fallback_chat_model(settings: Settings | None = None) -> BaseChatModel | None:
    """Build the local fallback chat model, or None when no fallback is configured."""
    settings = settings or get_settings()
    if not settings.fallback_llm_provider:
        return None
    return _build_model(
        settings.fallback_llm_provider,
        settings.fallback_llm_model,
        settings.fallback_llm_base_url,
        settings,
    )


def build_vision_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build the vision-capable model that multimodal tasks are auto-routed to."""
    settings = settings or get_settings()
    return _build_model(
        settings.vision_llm_provider,
        settings.vision_llm_model,
        settings.llm_base_url,
        settings,
    )


def _is_multimodal(user_content: UserContent) -> bool:
    if isinstance(user_content, str):
        return False
    return any(part.get("type") != "text" for part in user_content)


def _content_length(user_content: UserContent) -> int:
    if isinstance(user_content, str):
        return len(user_content)
    return sum(len(p.get("text", "")) for p in user_content if p.get("type") == "text")


def _invoke_structured[T: BaseModel](
    chat: BaseChatModel,
    *,
    system: str,
    user_content: UserContent,
    response_model: type[T],
    call_name: str,
    settings: Settings,
) -> T:
    """Run one chat model through the retry/repair loop. Raises LLMGatewayError."""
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
        except Exception as exc:  # noqa: BLE001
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
                "call=%s attempts=%d latency=%.2fs chars=%d",
                call_name,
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
        f"call={call_name!r} failed after {settings.max_retries} attempts. "
        f"Last error: {last_error}"
    )
    raise LLMGatewayError(msg) from last_error


def structured_completion[T: BaseModel](
    *,
    system: str,
    user_content: UserContent,
    response_model: type[T],
    call_name: str,
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
) -> T:
    settings = settings or get_settings()
    if (
        _is_multimodal(user_content)
        and settings.llm_provider != settings.vision_llm_provider
    ):
        # Multimodal tasks (e.g. scanned CVs) always go to the vision provider unless the
        # primary already is it -- the local openai/qwen model has no vision support.
        logger.warning(
            "call=%s routing multimodal content to vision provider %s/%s (primary %r)",
            call_name,
            settings.vision_llm_provider,
            settings.vision_llm_model,
            settings.llm_provider,
        )
        return _invoke_structured(
            build_vision_chat_model(settings),
            system=system,
            user_content=user_content,
            response_model=response_model,
            call_name=f"{call_name}[vision]",
            settings=settings,
        )
    try:
        primary = chat_model if chat_model is not None else build_chat_model(settings)
        return _invoke_structured(
            primary,
            system=system,
            user_content=user_content,
            response_model=response_model,
            call_name=call_name,
            settings=settings,
        )
    except (
        Exception
    ) as primary_error:  # resilience boundary: fall back on ANY primary failure
        fallback = build_fallback_chat_model(settings)
        if fallback is None:
            raise
        logger.warning(
            "call=%s primary model failed (%s: %s); falling back to local %s/%s at %s",
            call_name,
            type(primary_error).__name__,
            primary_error,
            settings.fallback_llm_provider,
            settings.fallback_llm_model,
            settings.fallback_llm_base_url,
        )
        return _invoke_structured(
            fallback,
            system=system,
            user_content=user_content,
            response_model=response_model,
            call_name=f"{call_name}[fallback]",
            settings=settings,
        )


def _backoff(settings: Settings, attempt: int) -> None:
    if attempt >= settings.max_retries:
        return
    time.sleep(settings.retry_base_delay * (2 ** (attempt - 1)))


# ---------------------------------------------------------------------------
# Isolated LLM provider resolution (formerly evaluation.engine.llm_factory).
#
# Coexists with structured_completion/build_chat_model above: those build the
# Settings-driven parsing gateway; resolve_llm below builds an ad-hoc chat model
# for the evaluation/feedback path from a bare model name, with its own keys.
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_KEY = (
    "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"
)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
INCEPTION_BASE_URL = "https://api.inceptionlabs.ai/v1"


def get_google_api_key() -> str | None:
    """Retrieve Google API key from environment."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def get_openrouter_api_key() -> str:
    """Retrieve OpenRouter API key from environment with fallback."""
    return os.environ.get("OPENROUTER_API_KEY") or DEFAULT_OPENROUTER_KEY


def get_inception_api_key() -> str:
    """Retrieve the Inception API key without falling back to embedded credentials."""
    api_key = os.environ.get("INCEPTION_API_KEY")
    if not api_key:
        raise ValueError(
            "INCEPTION_API_KEY is required for Inception models. "
            "Set it in the environment or the repository .env file."
        )
    return api_key


def detect_provider(model_name: str) -> str:
    """Detect whether a model string targets 'inception', 'google', or 'openrouter'."""
    if model_name.startswith(("inception/", "mercury")):
        return "inception"
    if (
        model_name.startswith("openrouter/")
        or ":free" in model_name
        or "openai/" in model_name
        or "anthropic/" in model_name
        or "deepseek/" in model_name
        or "meta-llama/" in model_name
        or "mistralai/" in model_name
        or "cohere/" in model_name
        or "nvidia/" in model_name
        or "poolside/" in model_name
        or "inclusionai/" in model_name
        or (model_name.startswith("google/") and ":free" in model_name)
    ):
        return "openrouter"
    if model_name.startswith(("gemini", "gemma", "models/gemini", "google/")):
        return "google"
    if "/" in model_name:
        return "openrouter"
    return "inception"


def resolve_llm(
    model: ModelName | str | Any = ModelName.INCEPTION_MERCURY_2,
    temperature: float = 0.0,
    max_retries: int = 6,
    max_tokens: int | None = None,
) -> Any:
    """Resolve a ModelName, string, or existing chat-model instance to a chat model."""
    if model is None:
        model = ModelName.INCEPTION_MERCURY_2

    if isinstance(model, Runnable) or (
        hasattr(model, "invoke") and hasattr(model, "with_structured_output")
    ):
        return model

    model_str = model.value if isinstance(model, ModelName) else str(model)
    provider = detect_provider(model_str)

    if provider == "inception":
        inception_key = get_inception_api_key()
        logger.info("Resolving Inception model '%s'", model_str)
        target_model = model_str.removeprefix("inception/")
        kwargs: dict[str, Any] = {
            "model": target_model,
            "api_key": SecretStr(inception_key),
            "base_url": INCEPTION_BASE_URL,
            "temperature": temperature,
            "max_retries": max_retries,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return ChatOpenAI(
            **kwargs,
        )

    if provider == "google":
        google_key = get_google_api_key()
        logger.info("Resolving Google model '%s'", model_str)
        kwargs: dict[str, Any] = {
            "model": model_str,
            "temperature": temperature,
            "max_retries": max_retries,
        }
        if google_key:
            kwargs["google_api_key"] = google_key
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "openrouter":
        openrouter_key = get_openrouter_api_key()
        logger.info("Resolving OpenRouter model '%s'", model_str)
        target_model = model_str
        if target_model.startswith("openrouter/") and target_model != "openrouter/free":
            target_model = target_model[len("openrouter/") :]
        return ChatOpenAI(
            model=target_model,
            api_key=SecretStr(openrouter_key),
            base_url=OPENROUTER_BASE_URL,
            temperature=temperature,
            max_retries=max_retries,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    raise ValueError(f"Unknown provider '{provider}' for model '{model_str}'")


class _StructuredFallback:
    """Wrap a primary chat model so every structured-output chain built from it gains a
    local-model fallback (LangChain ``with_fallbacks``). Used by the evaluation and
    feedback pipelines so a mercury-2 outage degrades to the local qwen model instead of
    failing the interview."""

    def __init__(self, primary: Any, fallback: Any) -> None:
        self._primary = primary
        self._fallback = fallback

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return self._primary.with_structured_output(schema, **kwargs).with_fallbacks(
            [self._fallback.with_structured_output(schema, **kwargs)]
        )

    def __getattr__(self, name: str) -> Any:
        if name in ("_primary", "_fallback"):
            raise AttributeError(name)
        return getattr(self._primary, name)


def resolve_resilient_llm(
    model: ModelName | str | Any = ModelName.INCEPTION_MERCURY_2,
    temperature: float = 0.0,
) -> Any:
    """Resolve a model and bake in the local fallback for its structured-output chains.

    An already-built model instance (tests, explicit injection) is returned untouched, so
    only the default mercury-2 resolution path picks up the automatic fallback.
    """
    if isinstance(model, Runnable) or (
        hasattr(model, "invoke") and hasattr(model, "with_structured_output")
    ):
        return model
    primary = resolve_llm(model, temperature=temperature)
    fallback = build_fallback_chat_model()
    if fallback is None:
        return primary
    return _StructuredFallback(primary, fallback)
