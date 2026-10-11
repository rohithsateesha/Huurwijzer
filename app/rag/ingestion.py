"""Ingestion: taking a document into the system so it becomes searchable.

text -> chunks -> vectors -> rows in the database
"""

from dataclasses import dataclass

import psycopg

from app.rag.chunking import split_into_chunks
from app.rag.embeddings import Embedder


@dataclass
class StoredDocument:
    document_id: int
    chunk_count: int


def store_document(
    connection: psycopg.Connection,
    embedder: Embedder,
    filename: str,
    text: str,
) -> StoredDocument:
    """Split the text into chunks, embed them and insert everything into the database.

    This does NOT commit. The caller decides when to commit, so the document and
    all its chunks are saved together, or (if anything fails) not at all.
    """
    chunks = split_into_chunks(text)

    # Embed first, before touching the database: if the model fails,
    # nothing has been written yet.
    vectors = embedder.embed_texts(chunks)

    document_row = connection.execute(
        "INSERT INTO documents (filename) VALUES (%s) RETURNING id",
        (filename,),
    ).fetchone()
    document_id = document_row[0]

    for chunk_index, chunk_text in enumerate(chunks):
        connection.execute(
            """
            INSERT INTO chunks (document_id, chunk_index, content, embedding)
            VALUES (%s, %s, %s, %s)
            """,
            (document_id, chunk_index, chunk_text, vectors[chunk_index]),
        )

    return StoredDocument(document_id=document_id, chunk_count=len(chunks))
