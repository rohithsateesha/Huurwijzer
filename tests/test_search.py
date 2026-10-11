from collections.abc import Iterator

import numpy
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_embedder
from app.main import app
from app.rag.embeddings import EMBEDDING_DIMENSIONS

PETS_FILENAME: str = "test_search_huisregels.txt"
RENT_FILENAME: str = "test_search_betaling.txt"


class KeywordFakeEmbedder:
    """A pretend embedding model with a very simple idea of "meaning":

    texts about pets (containing "huisdier" or "kat") point one way,
    every other text points another way. Instant, and fully predictable.
    """

    def embed_texts(self, texts: list[str]) -> list[numpy.ndarray]:
        vectors: list[numpy.ndarray] = []
        for text in texts:
            vector = numpy.zeros(EMBEDDING_DIMENSIONS)
            lowercase_text = text.lower()
            if "huisdier" in lowercase_text or "kat" in lowercase_text:
                vector[0] = 1.0
            else:
                vector[1] = 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def test_client() -> Iterator[TestClient]:
    app.dependency_overrides[get_embedder] = KeywordFakeEmbedder
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_search_returns_the_most_similar_chunk_first(
    test_client: TestClient, database_connection: psycopg.Connection
) -> None:
    try:
        test_client.post("/documents", files={"file": (PETS_FILENAME, b"Huisdieren zijn toegestaan.", "text/plain")})
        test_client.post("/documents", files={"file": (RENT_FILENAME, b"De huur is 900 euro per maand.", "text/plain")})

        response = test_client.post("/search", json={"question": "Mag ik een kat houden?", "top_k": 2})

        assert response.status_code == 200
        best_result = response.json()["results"][0]
        assert best_result["filename"] == PETS_FILENAME
        assert best_result["similarity"] == pytest.approx(1.0)
    finally:
        database_connection.execute(
            "DELETE FROM documents WHERE filename IN (%s, %s)", (PETS_FILENAME, RENT_FILENAME)
        )
        database_connection.commit()


def test_empty_question_is_rejected(test_client: TestClient) -> None:
    response = test_client.post("/search", json={"question": ""})

    assert response.status_code == 422


def test_too_many_results_requested_is_rejected(test_client: TestClient) -> None:
    response = test_client.post("/search", json={"question": "huur", "top_k": 500})

    assert response.status_code == 422
