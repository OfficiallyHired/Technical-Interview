"""Unit tests for LLM factory, provider detection, and API key switching logic."""

import os
from unittest.mock import patch
import pytest

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from eval_engine.llm_factory import detect_provider, get_openrouter_api_key, resolve_llm
from eval_engine.models import ModelName


def test_detect_provider_google():
    assert detect_provider("gemini-2.0-flash") == "google"
    assert detect_provider("gemini-1.5-pro") == "google"
    assert detect_provider("gemma-4-31b-it") == "google"
    assert detect_provider(ModelName.GEMINI_FLASH) == "google"


def test_detect_provider_openrouter():
    assert detect_provider("openai/gpt-4o") == "openrouter"
    assert detect_provider("anthropic/claude-3.5-sonnet") == "openrouter"
    assert detect_provider("deepseek/deepseek-r1") == "openrouter"
    assert detect_provider("inclusionai/ling-3.0-flash:free") == "openrouter"
    assert detect_provider("openrouter/free") == "openrouter"
    assert detect_provider(ModelName.OPENROUTER_FREE) == "openrouter"
    assert detect_provider(ModelName.OPENROUTER_GPT_4O) == "openrouter"
    assert detect_provider(ModelName.OPENROUTER_NEMOTRON_3_ULTRA_FREE) == "openrouter"


def test_resolve_llm_google():
    llm = resolve_llm("gemini-2.0-flash")
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-2.0-flash"


def test_resolve_llm_openrouter():
    llm = resolve_llm("openai/gpt-4o")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "openai/gpt-4o"
    assert str(llm.openai_api_base).rstrip("/") == "https://openrouter.ai/api/v1"
    # Verify OpenRouter key is set
    key_secret = llm.openai_api_key.get_secret_value() if hasattr(llm.openai_api_key, "get_secret_value") else llm.openai_api_key
    assert key_secret.startswith("sk-or-v1-")


def test_resolve_llm_free_openrouter_model():
    llm = resolve_llm(ModelName.OPENROUTER_LING_3_FLASH_FREE)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "inclusionai/ling-3.0-flash:free"
    assert str(llm.openai_api_base).rstrip("/") == "https://openrouter.ai/api/v1"


def test_resolve_llm_passthrough_custom_llm():
    dummy_llm = ChatOpenAI(model_name="custom", openai_api_key="fake")
    resolved = resolve_llm(dummy_llm)
    assert resolved is dummy_llm


def test_openrouter_api_key_env_override():
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-custom-key"}):
        assert get_openrouter_api_key() == "sk-test-custom-key"
        llm = resolve_llm("anthropic/claude-3.5-sonnet")
        key_secret = llm.openai_api_key.get_secret_value() if hasattr(llm.openai_api_key, "get_secret_value") else llm.openai_api_key
        assert key_secret == "sk-test-custom-key"
