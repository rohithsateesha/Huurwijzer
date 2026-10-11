from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The LLM providers we know how to talk to. Adding a provider later means
# adding its name here and writing one new client class (step 7).
LLMProviderName = Literal["claude", "openai", "grok"]

# Where embeddings are made (see `embedding_provider` below).
EmbeddingProviderName = Literal["local", "openai"]


class Settings(BaseSettings):
    """All configuration for the app, read from environment variables or the .env file.

    Each field name maps to an environment variable with the same name in
    capitals, e.g. `llm_provider` is read from `LLM_PROVIDER`.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Which LLM writes the answers.
    llm_provider: LLMProviderName = "claude"

    # API keys are SecretStr so they show up as '**********' if printed or logged.
    # They are optional here: the app only needs the key of the provider you pick.
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-5"

    openai_api_key: SecretStr | None = None
    openai_model: str = ""

    xai_api_key: SecretStr | None = None
    xai_model: str = ""

    # Which model turns text into vectors.
    #   local:  open-source model on this computer (free, private, 384 numbers per vector)
    #   openai: OpenAI's embedding API, uses OPENAI_API_KEY (paid, 1536 numbers for text-embedding-3-small)
    # Switching provider or model means: update `vector(...)` in app/db/schema.sql
    # and EMBEDDING_DIMENSIONS in app/rag/embeddings.py, then re-upload all documents.
    embedding_provider: EmbeddingProviderName = "local"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Postgres connection string (used from step 2).
    database_url: str = "postgresql://huurwijzer:huurwijzer@localhost:5432/huurwijzer"


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them everywhere after that."""
    return Settings()
