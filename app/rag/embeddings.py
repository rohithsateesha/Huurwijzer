"""Turning text into embeddings (vectors of numbers that represent meaning).

The rest of the app only uses the `Embedder` contract below. Which class is used
is decided by EMBEDDING_PROVIDER in .env (see `create_embedder` at the bottom).

Remember: vectors from different models can't be compared with each other.
Switching models means re-embedding every stored chunk, and updating the
vector size if the new model uses a different size.
"""

from typing import Protocol

import numpy
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from app.config import Settings
from app.llm.factory import require_api_key

# How many numbers each stored vector has. Must match `vector(...)` in app/db/schema.sql.
# 1536 = text-embedding-3-small. (The local model uses 384.)
EMBEDDING_DIMENSIONS: int = 1536

# OpenAI accepts many texts per request; we send them in groups of this size
# so one huge document doesn't become one huge request.
OPENAI_BATCH_SIZE: int = 100


class Embedder(Protocol):
    """Anything that can turn a list of texts into a list of vectors."""

    def embed_texts(self, texts: list[str]) -> list[numpy.ndarray]:
        """Return one vector per text, in the same order as the texts."""
        ...


class LocalEmbedder:
    """Runs an open-source sentence-transformers model on this computer.

    The model is downloaded the first time and stored locally, after that it
    works offline. Create this object once and reuse it: loading the model
    takes seconds, while embedding a few texts takes milliseconds.
    """

    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[numpy.ndarray]:
        if not texts:
            return []

        # normalize_embeddings=True scales every vector to length 1.
        # Then only the direction matters, which is what cosine distance compares.
        vectors = self.model.encode(texts, normalize_embeddings=True)

        # encode() returns one big table (one row per text).
        # We turn it into a plain list with one vector per text.
        return list(vectors)

    def count_tokens(self, text: str) -> int:
        """How many tokens the model sees for this text (used to check chunk size).

        This includes the special start and end tokens the model adds itself,
        because those also count towards the limit.
        """
        token_ids = self.model.tokenizer(text)["input_ids"]
        return len(token_ids)

    def max_tokens(self) -> int:
        """The most tokens the model reads; anything longer is silently cut off."""
        return self.model.max_seq_length


class OpenAIEmbedder:
    """Sends texts to OpenAI's embedding API (e.g. text-embedding-3-small).

    Note: the text of every chunk and every question is sent to OpenAI.
    OpenAI's vectors already have length 1, so no normalizing is needed.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[numpy.ndarray]:
        vectors: list[numpy.ndarray] = []

        for batch_start in range(0, len(texts), OPENAI_BATCH_SIZE):
            batch = texts[batch_start : batch_start + OPENAI_BATCH_SIZE]
            response = self.client.embeddings.create(model=self.model, input=batch)

            # Each item says which input it belongs to (`index`).
            # Sort by it, so vector N always belongs to text N.
            items_in_input_order = sorted(response.data, key=lambda item: item.index)
            for item in items_in_input_order:
                vectors.append(numpy.array(item.embedding, dtype=numpy.float32))

        return vectors


def create_embedder(settings: Settings) -> Embedder:
    """Build the embedder chosen by EMBEDDING_PROVIDER in .env."""
    if settings.embedding_provider == "openai":
        api_key = require_api_key(settings.openai_api_key, "OPENAI_API_KEY")
        return OpenAIEmbedder(api_key=api_key, model=settings.embedding_model)

    return LocalEmbedder(settings.embedding_model)
