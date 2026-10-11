"""Builds the right LLM client based on LLM_PROVIDER in the settings."""

from pydantic import SecretStr

from app.config import Settings
from app.llm.anthropic_client import AnthropicClient
from app.llm.base import LLMClient
from app.llm.openai_compatible_client import OpenAICompatibleClient

XAI_BASE_URL: str = "https://api.x.ai/v1"


class LLMConfigurationError(Exception):
    """A required setting (API key or model name) is missing from .env."""


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "claude":
        api_key = require_api_key(settings.anthropic_api_key, "ANTHROPIC_API_KEY")
        model = require_model(settings.anthropic_model, "ANTHROPIC_MODEL")
        return AnthropicClient(api_key=api_key, model=model)

    if settings.llm_provider == "openai":
        api_key = require_api_key(settings.openai_api_key, "OPENAI_API_KEY")
        model = require_model(settings.openai_model, "OPENAI_MODEL")
        return OpenAICompatibleClient(api_key=api_key, model=model)

    if settings.llm_provider == "grok":
        api_key = require_api_key(settings.xai_api_key, "XAI_API_KEY")
        model = require_model(settings.xai_model, "XAI_MODEL")
        return OpenAICompatibleClient(api_key=api_key, model=model, base_url=XAI_BASE_URL)

    raise LLMConfigurationError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")


def require_api_key(api_key: SecretStr | None, setting_name: str) -> str:
    if api_key is None or not api_key.get_secret_value():
        raise LLMConfigurationError(f"{setting_name} is missing. Add it to your .env file.")
    return api_key.get_secret_value()


def require_model(model: str, setting_name: str) -> str:
    if not model:
        raise LLMConfigurationError(f"{setting_name} is missing. Add it to your .env file.")
    return model
