"""Things endpoints need, handed to them by FastAPI's Depends(...).

Tests can replace any of these with app.dependency_overrides,
for example to use a fake embedder instead of the real model.
"""

from collections.abc import Iterator
from functools import lru_cache

import psycopg

from app.config import get_settings
from app.db.connection import connect
from app.rag.embeddings import Embedder, create_embedder


@lru_cache
def get_embedder() -> Embedder:
    """Create the embedder once (first request) and reuse it after that."""
    return create_embedder(get_settings())


def get_database_connection() -> Iterator[psycopg.Connection]:
    """Open a database connection for one request and always close it afterwards.

    Closing without commit() throws away any unsaved changes, so an endpoint
    that crashes halfway never leaves half-saved data behind.
    """
    connection = connect(get_settings().database_url)
    try:
        yield connection
    finally:
        connection.close()
