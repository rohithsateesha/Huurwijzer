import pytest
from pydantic import ValidationError

from app.config import Settings

# Every test passes _env_file=None so a real .env on your machine
# can't change the results. Values come only from monkeypatch.


def test_settings_read_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    monkeypatch.setenv("XAI_API_KEY", "test-key-123")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "grok"
    assert settings.xai_api_key is not None
    assert settings.xai_api_key.get_secret_value() == "test-key-123"


def test_api_key_is_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "super-secret")

    settings = Settings(_env_file=None)

    assert "super-secret" not in str(settings)


def test_unknown_llm_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "some-other-ai")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
