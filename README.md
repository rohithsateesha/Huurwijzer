# Huurwijzer

An AI assistant for Dutch property managers and their tenants. Upload rental documents
(contracts, house rules) and ask questions about them in Dutch or English.

This is a learning project for AI engineering: everything is built from plain Python and
the official provider SDKs, without frameworks like LangChain, so every step is visible.

## How it works

Huurwijzer uses **RAG** (Retrieval-Augmented Generation): first find the relevant text
in your documents, then let an LLM answer using only that text.

```
Upload:   file (.txt/.md/.pdf) → text → chunks of 60 words → embeddings → Postgres + pgvector
Question: question → embedding → nearest chunks (cosine distance) → LLM → answer with sources
```

- **Chunking**: documents are split into 60-word pieces with 15 words of overlap.
- **Embeddings**: each chunk becomes a vector of numbers that represents its meaning
  (OpenAI `text-embedding-3-small` or a free local model).
- **Search**: Postgres with the pgvector extension finds the chunks closest to the question.
- **Answer**: an LLM (Claude, OpenAI or Grok) writes the answer from those chunks.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Configuration (`.env`) | ✅ |
| 2 | Postgres + pgvector database | ✅ |
| 3 | Chunking | ✅ |
| 4 | Embeddings (local or OpenAI) | ✅ |
| 5 | Upload API + upload button (.txt, .md, .pdf) | ✅ |
| 6 | Semantic search | ✅ |
| 7 | LLM providers (Claude, OpenAI, Grok) | ✅ |
| 8 | RAG chat: answers with sources | ⏳ next |

Right now the chat box shows the matching document chunks directly. Step 8 replaces
that with a written answer from the LLM.

## Requirements

- Python 3.11+
- Docker Desktop (runs the database; on Windows this needs WSL 2)
- An API key for at least one provider (OpenAI, Anthropic or xAI)

## Setup

**1. Install the Python packages**

```
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

**2. Create a `.env` file** in the project folder. It is git-ignored, so your keys are never committed.

```
# Which LLM writes the answers: claude | openai | grok
LLM_PROVIDER=openai

# Only the key and model for the provider you use are needed.
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-sonnet-5-5
OPENAI_API_KEY=
OPENAI_MODEL=
XAI_API_KEY=
XAI_MODEL=

# Embeddings: local | openai (openai uses OPENAI_API_KEY)
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small

DATABASE_URL=postgresql://huurwijzer:huurwijzer@localhost:5432/huurwijzer
```

**3. Start the database and create the tables**

```
docker compose up -d
python -m app.db.init_db
```

**4. Run the app**

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 to upload documents and ask questions.
The API documentation (with a "Try it out" form per endpoint) is at http://127.0.0.1:8000/docs.

## API

| Endpoint | What it does |
|---|---|
| `GET /` | The web page |
| `POST /documents` | Upload a `.txt`, `.md` (max 1 MB) or `.pdf` (max 10 MB, must contain text, scans are not supported) |
| `POST /search` | `{"question": "...", "top_k": 5}` → the most similar chunks with filename and similarity score |
| `POST /chat` | Placeholder (echo) until step 8 |

## Switching providers

- **LLM**: change `LLM_PROVIDER` in `.env` and fill in that provider's key and model.
  Grok uses the same client as OpenAI, because xAI's API follows OpenAI's format.
- **Embeddings**: vectors from different models can't be compared, and the vector size must
  match the database. To switch, change `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL`, update
  `vector(...)` in `app/db/schema.sql` and `EMBEDDING_DIMENSIONS` in `app/rag/embeddings.py`
  (384 for the local model, 1536 for `text-embedding-3-small`), drop the tables,
  run `python -m app.db.init_db` again and re-upload your documents.

Note: with `EMBEDDING_PROVIDER=openai`, document text is sent to OpenAI. Use `local` to keep
documents on your own machine.

## Tests

```
pytest
```

Tests use fake embedders and fake API clients, so they never call a paid API.
Database tests are skipped automatically when Postgres isn't running.

## Project structure

```
app/
  main.py              endpoints (upload, search, chat, web page)
  config.py            settings read from .env
  dependencies.py      embedder and database connection for the endpoints
  schemas.py           request and response formats
  db/                  database schema and connection
  rag/                 chunking, embeddings, PDF reading, ingestion, search
  llm/                 LLM clients (Claude, OpenAI/Grok) and the factory that picks one
  static/index.html    the web page
tests/                 one test file per feature
docker-compose.yml     Postgres + pgvector
```

## License

MIT, see [LICENSE](LICENSE).
