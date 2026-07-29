"""Isolated LLM provider resolution & API key management.

Supports seamless switching between:
- Google Native Models (via ChatGoogleGenerativeAI using GOOGLE_API_KEY / GEMINI_API_KEY)
- OpenRouter & Multi-vendor Models (via ChatOpenAI using OPENROUTER_API_KEY)
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from eval_engine.logger import get_logger
from eval_engine.models import ModelName

logger = get_logger(__name__)

# Automatically load .env from workspace or eval_engine root if present
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

DEFAULT_OPENROUTER_KEY = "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"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_google_api_key() -> str | None:
    """Retrieve Google API key from environment."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def get_openrouter_api_key() -> str:
    """Retrieve OpenRouter API key from environment with fallback."""
    return os.environ.get("OPENROUTER_API_KEY") or DEFAULT_OPENROUTER_KEY


def detect_provider(model_name: str) -> str:
    """Detect whether a model string is intended for 'google' or 'openrouter' provider."""
    # OpenRouter specific markers or multi-vendor prefixes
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

    # Native Google models
    if (
        model_name.startswith("gemini")
        or model_name.startswith("gemma")
        or model_name.startswith("models/gemini")
        or model_name.startswith("google/")
    ):
        return "google"

    # Default to openrouter if vendor slash is present, otherwise google
    if "/" in model_name:
        return "openrouter"

    return "google"


def resolve_llm(
    model: ModelName | str | Any = ModelName.GEMINI_FLASH,
    temperature: float = 0.0,
    max_retries: int = 6,
) -> Any:
    """Resolve ModelName enum, string model name, or LLM instance to a Chat model with the appropriate API key."""
    if model is None:
        model = ModelName.GEMINI_FLASH

    # If already a LangChain Runnable or Chat model instance, return as-is
    if isinstance(model, Runnable) or (
        hasattr(model, "invoke") and hasattr(model, "with_structured_output")
    ):
        return model

    model_str = model.value if isinstance(model, ModelName) else str(model)
    provider = detect_provider(model_str)

    if provider == "google":
        google_key = get_google_api_key()
        logger.info(f"Resolving Google model '{model_str}'")
        kwargs: dict[str, Any] = {
            "model": model_str,
            "temperature": temperature,
            "max_retries": max_retries,
        }
        if google_key:
            kwargs["google_api_key"] = google_key
        return ChatGoogleGenerativeAI(**kwargs)

    elif provider == "openrouter":
        openrouter_key = get_openrouter_api_key()
        logger.info(f"Resolving OpenRouter model '{model_str}'")
        
        # Handle openrouter/ prefix
        target_model = model_str
        if target_model.startswith("openrouter/"):
            # keep as openrouter/free or strip openrouter/ prefix for specific providers
            if target_model != "openrouter/free":
                target_model = target_model[len("openrouter/") :]

        return ChatOpenAI(
            model_name=target_model,
            openai_api_key=openrouter_key,
            openai_api_base=OPENROUTER_BASE_URL,
            temperature=temperature,
            max_retries=max_retries,
        )

    else:
        raise ValueError(f"Unknown provider '{provider}' for model '{model_str}'")
