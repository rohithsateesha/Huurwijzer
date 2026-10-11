"""Tests for the embedders.

The LocalEmbedder tests load the real local model (the first run downloads it).
The OpenAIEmbedder tests use a fake OpenAI client, so they never call the paid API.
"""

from types import SimpleNamespace

import numpy
import pytest

from app.config import Settings
from app.llm.factory import LLMConfigurationError
from app.rag.chunking import split_into_chunks
from app.rag.embeddings import LocalEmbedder, OpenAIEmbedder, create_embedder

# The local model is tested by name, independent of what .env currently uses.
LOCAL_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXPECTED_VECTOR_SIZE: int = 384  # the local model's vector size

# A realistic piece of a Dutch rental contract (well over 60 words).
CONTRACT_TEXT: str = """
Artikel 4. Huurprijs en betaling. De huurder betaalt maandelijks een huurprijs van negenhonderd euro,
vermeerderd met een voorschot servicekosten van vijfenzeventig euro. De betaling dient uiterlijk op de
eerste dag van iedere kalendermaand te zijn bijgeschreven op de rekening van de verhuurder.
Artikel 5. Huisdieren. Het houden van huisdieren in het gehuurde is uitsluitend toegestaan na voorafgaande
schriftelijke toestemming van de verhuurder. De huurder is aansprakelijk voor alle schade die door
huisdieren wordt veroorzaakt aan het gehuurde, de gemeenschappelijke ruimten en de tuin.
Artikel 6. Onderhoud. Kleine herstellingen, zoals het vervangen van lampen, kranen en sloten, komen voor
rekening van de huurder. Groot onderhoud aan de verwarmingsinstallatie wordt door de verhuurder verzorgd.
"""


# scope="module": load the model once for all tests in this file, not once per test.
@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    return LocalEmbedder(LOCAL_MODEL_NAME)


def cosine_similarity(vector_a: numpy.ndarray, vector_b: numpy.ndarray) -> float:
    """1.0 = same direction (same meaning), 0 = unrelated.

    Our vectors are normalized to length 1, so the dot product is the cosine similarity.
    """
    return float(numpy.dot(vector_a, vector_b))


def test_every_text_gets_one_vector_of_the_right_size(embedder: LocalEmbedder) -> None:
    vectors = embedder.embed_texts(["Mag ik een kat houden?", "De huur is €900 per maand."])

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == EXPECTED_VECTOR_SIZE


def test_empty_list_gives_no_vectors(embedder: LocalEmbedder) -> None:
    assert embedder.embed_texts([]) == []


def test_similar_meaning_is_closer_than_different_meaning(embedder: LocalEmbedder) -> None:
    question, pets_text, rent_text = embedder.embed_texts([
        "Mag ik een kat houden?",
        "Huisdieren zijn toegestaan met toestemming van de verhuurder.",
        "De huur moet voor de eerste van de maand betaald worden.",
    ])

    similarity_to_pets = cosine_similarity(question, pets_text)
    similarity_to_rent = cosine_similarity(question, rent_text)

    assert similarity_to_pets > similarity_to_rent


def test_default_chunks_fit_within_the_model_token_limit(embedder: LocalEmbedder) -> None:
    chunks = split_into_chunks(CONTRACT_TEXT)

    for chunk in chunks:
        token_count = embedder.count_tokens(chunk)
        assert token_count <= embedder.max_tokens(), (
            f"Chunk has {token_count} tokens, but the model only reads {embedder.max_tokens()}"
        )


# ---- OpenAIEmbedder (with a fake OpenAI client) ----


class FakeOpenAIEmbeddingsAPI:
    """Pretends to be `client.embeddings`. Remembers every request it gets.

    Like the real API, it returns items with an `index` and an `embedding`, and
    returns them in REVERSED order, to prove our code sorts them back correctly.
    """

    def __init__(self) -> None:
        self.received_batches: list[list[str]] = []

    def create(self, model: str, input: list[str]) -> SimpleNamespace:
        self.received_batches.append(input)
        items = []
        for index, text in enumerate(input):
            # Put the text's length in the vector, so we can tell vectors apart.
            items.append(SimpleNamespace(index=index, embedding=[float(len(text)), 0.0, 0.0]))
        items.reverse()
        return SimpleNamespace(data=items)


def make_openai_embedder_with_fake_api() -> tuple[OpenAIEmbedder, FakeOpenAIEmbeddingsAPI]:
    embedder = OpenAIEmbedder(api_key="fake-key", model="text-embedding-3-small")
    fake_api = FakeOpenAIEmbeddingsAPI()
    embedder.client = SimpleNamespace(embeddings=fake_api)
    return embedder, fake_api


def test_openai_vectors_come_back_in_the_same_order_as_the_texts() -> None:
    embedder, _ = make_openai_embedder_with_fake_api()

    vectors = embedder.embed_texts(["a", "bbb", "cc"])

    first_numbers = [vector[0] for vector in vectors]
    assert first_numbers == [1.0, 3.0, 2.0]  # lengths of "a", "bbb", "cc"


def test_openai_texts_are_sent_in_batches() -> None:
    embedder, fake_api = make_openai_embedder_with_fake_api()

    vectors = embedder.embed_texts(["text"] * 250)

    assert len(vectors) == 250
    batch_sizes = [len(batch) for batch in fake_api.received_batches]
    assert batch_sizes == [100, 100, 50]


def test_openai_empty_list_makes_no_request() -> None:
    embedder, fake_api = make_openai_embedder_with_fake_api()

    assert embedder.embed_texts([]) == []
    assert fake_api.received_batches == []


def test_openai_provider_without_key_gives_clear_error() -> None:
    settings = Settings(_env_file=None, embedding_provider="openai", embedding_model="text-embedding-3-small")

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        create_embedder(settings)
