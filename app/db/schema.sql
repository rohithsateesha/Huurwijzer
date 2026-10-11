-- Turn on the pgvector extension so Postgres understands the `vector` type.
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded file.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename    TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per piece (chunk) of a document, together with its embedding.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- ON DELETE CASCADE: deleting a document also deletes its chunks.
    document_id BIGINT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    -- Position of the chunk inside the document (0, 1, 2, ...).
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    -- 1536 numbers, because text-embedding-3-small produces 1536 numbers per text.
    -- Must match EMBEDDING_DIMENSIONS in app/rag/embeddings.py.
    -- Changing it on an existing database: drop the tables, run init_db, re-upload documents.
    embedding   vector(1536) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- HNSW index: lets Postgres find the nearest vectors quickly without comparing
-- the question to every single chunk. vector_cosine_ops = use cosine distance (<=>).
CREATE INDEX IF NOT EXISTS chunks_embedding_index
    ON chunks USING hnsw (embedding vector_cosine_ops);
