"""Unit tests for LLM factory, provider detection, and API key switching logic."""

import os
from unittest.mock import patch
import pytest

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from eval_engine.llm_factory import (
    detect_provider,
    get_inception_api_key,
    get_openrouter_api_key,
    resolve_llm,
)
from eval_engine.models import ModelName


def test_detect_provider_inception():
    assert detect_provider("mercury-2") == "inception"
    assert detect_provider("mercury") == "inception"
    assert detect_provider("inception/mercury-2") == "inception"
    assert detect_provider(ModelName.MERCURY_2) == "inception"
    assert detect_provider(ModelName.INCEPTION_MERCURY_2) == "inception"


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


def test_resolve_llm_inception_default():
    llm = resolve_llm()
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "mercury-2"
    assert str(llm.openai_api_base).rstrip("/") == "https://api.inceptionlabs.ai/v1"
    key_secret = llm.openai_api_key.get_secret_value() if hasattr(llm.openai_api_key, "get_secret_value") else llm.openai_api_key
    assert key_secret.startswith("sk_0a329b72")


def test_resolve_llm_google():
    llm = resolve_llm("gemini-2.0-flash")
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-2.0-flash"


def test_resolve_llm_openrouter():
    llm = resolve_llm("openai/gpt-4o")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "openai/gpt-4o"
    assert str(llm.openai_api_base).rstrip("/") == "https://openrouter.ai/api/v1"
    key_secret = llm.openai_api_key.get_secret_value() if hasattr(llm.openai_api_key, "get_secret_value") else llm.openai_api_key
    assert key_secret.startswith("sk-or-v1-")


def test_resolve_llm_passthrough_custom_llm():
    dummy_llm = ChatOpenAI(model_name="custom", openai_api_key="fake")
    resolved = resolve_llm(dummy_llm)
    assert resolved is dummy_llm


def test_inception_api_key_env_override():
    with patch.dict(
        os.environ,
        {
            "INCEPTION_API_KEY": "sk_test_custom_inception",
            "INCEPITON_API_KEY": "sk_test_custom_inception",
        },
    ):
        assert get_inception_api_key() == "sk_test_custom_inception"
        llm = resolve_llm("mercury-2")
        key_secret = (
            llm.openai_api_key.get_secret_value()
            if hasattr(llm.openai_api_key, "get_secret_value")
            else llm.openai_api_key
        )
        assert key_secret == "sk_test_custom_inception"
