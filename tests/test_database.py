"""Integration tests: these talk to the real Postgres from docker-compose.yml.

If Postgres isn't running, the tests are skipped instead of failing.
"""

import numpy
import psycopg

from app.rag.embeddings import EMBEDDING_DIMENSIONS

EMBEDDING_SIZE: int = EMBEDDING_DIMENSIONS

# The `database_connection` fixture lives in tests/conftest.py.


def make_vector(first_value: float, second_value: float) -> numpy.ndarray:
    """A full-size vector that is zero everywhere except the first two positions."""
    vector = numpy.zeros(EMBEDDING_SIZE)
    vector[0] = first_value
    vector[1] = second_value
    return vector


def test_nearest_chunk_is_found_first(database_connection: psycopg.Connection) -> None:
    document_id = database_connection.execute(
        "INSERT INTO documents (filename) VALUES (%s) RETURNING id",
        ("test_contract.txt",),
    ).fetchone()[0]

    # Two chunks pointing in very different directions.
    database_connection.execute(
        "INSERT INTO chunks (document_id, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
        (document_id, 0, "chunk about pets", make_vector(1.0, 0.0)),
    )
    database_connection.execute(
        "INSERT INTO chunks (document_id, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
        (document_id, 1, "chunk about rent", make_vector(0.0, 1.0)),
    )

    # A question vector that points almost the same way as "pets".
    question_vector = make_vector(0.9, 0.1)

    # <=> is pgvector's cosine distance: smaller number = more similar.
    rows = database_connection.execute(
        """
        SELECT content, embedding <=> %s AS distance
        FROM chunks
        WHERE document_id = %s
        ORDER BY distance
        """,
        (question_vector, document_id),
    ).fetchall()

    closest_content = rows[0][0]
    assert closest_content == "chunk about pets"
