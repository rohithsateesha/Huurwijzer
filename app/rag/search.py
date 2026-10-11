"""Semantic search: find the stored chunks whose meaning is closest to a question.

No LLM is involved here. The question is turned into a vector with the same
embedding model used for the documents, and Postgres finds the nearest vectors.
"""

from dataclasses import dataclass

import psycopg

from app.rag.embeddings import Embedder


@dataclass
class SearchResult:
    filename: str
    chunk_index: int
    content: str
    similarity: float  # 1.0 = same meaning, around 0 = unrelated


def search_chunks(
    connection: psycopg.Connection,
    embedder: Embedder,
    question: str,
    top_k: int = 5,
) -> list[SearchResult]:
    """Return the `top_k` chunks most similar to the question, best match first."""
    # Must be the same model that embedded the chunks, or the vectors can't be compared.
    question_vector = embedder.embed_texts([question])[0]

    # <=> is cosine distance (0 = same direction). We show 1 - distance as "similarity",
    # because "higher is better" is easier to read.
    # ORDER BY uses the distance itself (not the similarity) so Postgres can use
    # the HNSW index instead of comparing the question with every chunk.
    rows = connection.execute(
        """
        SELECT documents.filename,
               chunks.chunk_index,
               chunks.content,
               1 - (chunks.embedding <=> %(question_vector)s) AS similarity
        FROM chunks
        JOIN documents ON documents.id = chunks.document_id
        ORDER BY chunks.embedding <=> %(question_vector)s
        LIMIT %(top_k)s
        """,
        {"question_vector": question_vector, "top_k": top_k},
    ).fetchall()

    results: list[SearchResult] = []
    for filename, chunk_index, content, similarity in rows:
        results.append(
            SearchResult(
                filename=filename,
                chunk_index=chunk_index,
                content=content,
                similarity=round(float(similarity), 3),
            )
        )
    return results
