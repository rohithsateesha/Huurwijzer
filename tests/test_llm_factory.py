"""Tests for choosing the LLM provider. These never call a real API (no cost, no network)."""

import pytest

from app.config import Settings
from app.llm.anthropic_client import AnthropicClient
from app.llm.factory import XAI_BASE_URL, LLMConfigurationError, create_llm_client
from app.llm.openai_compatible_client import OpenAICompatibleClient


def make_settings(**values: str) -> Settings:
    """Settings built only from the given values, ignoring your real .env file."""
    return Settings(_env_file=None, **values)


def test_claude_provider_gives_anthropic_client() -> None:
    settings = make_settings(llm_provider="claude", anthropic_api_key="fake-key", anthropic_model="claude-sonnet-5-5")

    llm_client = create_llm_client(settings)

    assert isinstance(llm_client, AnthropicClient)
    assert llm_client.model == "claude-sonnet-5-5"


def test_openai_provider_gives_openai_compatible_client() -> None:
    settings = make_settings(llm_provider="openai", openai_api_key="fake-key", openai_model="some-openai-model")

    llm_client = create_llm_client(settings)

    assert isinstance(llm_client, OpenAICompatibleClient)
    assert "api.openai.com" in str(llm_client.client.base_url)


def test_grok_provider_uses_the_xai_address() -> None:
    settings = make_settings(llm_provider="grok", xai_api_key="fake-key", xai_model="some-grok-model")

    llm_client = create_llm_client(settings)

    assert isinstance(llm_client, OpenAICompatibleClient)
    assert str(llm_client.client.base_url).startswith(XAI_BASE_URL)


def test_missing_api_key_gives_clear_error() -> None:
    settings = make_settings(llm_provider="openai", openai_model="some-openai-model")

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        create_llm_client(settings)


def test_missing_model_gives_clear_error() -> None:
    settings = make_settings(llm_provider="grok", xai_api_key="fake-key")

    with pytest.raises(LLMConfigurationError, match="XAI_MODEL"):
        create_llm_client(settings)
