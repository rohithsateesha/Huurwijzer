from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

SCHEMA_SQL_PATH: Path = Path(__file__).parent / "schema.sql"


def create_tables(database_url: str) -> None:
    """Run schema.sql: turn on pgvector and create the tables if they don't exist yet.

    Safe to run many times, because every statement uses IF NOT EXISTS.
    """
    schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")

    # Leaving the `with` block commits the changes (or rolls back on an error).
    with psycopg.connect(database_url) as connection:
        connection.execute(schema_sql)


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection that can send and receive pgvector values.

    register_vector teaches psycopg how to convert between Python (numpy arrays)
    and the Postgres `vector` type. It needs the extension to exist, so call
    create_tables() at least once before using this.
    """
    connection = psycopg.connect(database_url)
    register_vector(connection)
    return connection
