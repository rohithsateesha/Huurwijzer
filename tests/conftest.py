"""Fixtures shared by several test files. pytest loads this file automatically."""

from collections.abc import Iterator

import psycopg
import pytest

from app.config import get_settings
from app.db.connection import connect, create_tables


@pytest.fixture
def database_connection() -> Iterator[psycopg.Connection]:
    """A connection to the real Postgres. Skips the test if Postgres isn't running."""
    database_url = get_settings().database_url
    try:
        create_tables(database_url)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (start it with: docker compose up -d)")

    connection = connect(database_url)
    yield connection
    # Undo anything the test inserted without committing.
    connection.rollback()
    connection.close()
