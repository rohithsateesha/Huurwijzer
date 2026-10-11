from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pypdf.errors import PdfReadError

from app.dependencies import get_database_connection, get_embedder
from app.rag.embeddings import Embedder
from app.rag.ingestion import store_document
from app.rag.pdf_reader import extract_text_from_pdf
from app.rag.search import search_chunks
from app.schemas import (
    ChatRequest,
    ChatResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UploadResponse,
)

INDEX_HTML_PATH: Path = Path(__file__).parent / "static" / "index.html"

ALLOWED_FILE_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".pdf")
MAX_TEXT_FILE_SIZE_BYTES: int = 1_000_000  # 1 MB for .txt and .md
MAX_PDF_FILE_SIZE_BYTES: int = 10_000_000  # 10 MB, PDFs are much bigger for the same text

app = FastAPI(title="Huurwijzer")


@app.get("/")
async def chat_page() -> FileResponse:
    return FileResponse(INDEX_HTML_PATH)


@app.post("/chat", response_model=ChatResponse)
async def chat(chat_request: ChatRequest) -> ChatResponse:
    # Echo only for now; later tasks replace this with the AI agent.
    return ChatResponse(reply=chat_request.message)


# A plain `def` (not `async def`) on purpose: embedding and the database calls
# block while they work. FastAPI runs plain `def` endpoints in a separate thread,
# so one slow upload doesn't freeze the whole server.
@app.post("/documents", response_model=UploadResponse)
def upload_document(
    file: UploadFile,
    embedder: Embedder = Depends(get_embedder),
    connection: psycopg.Connection = Depends(get_database_connection),
) -> UploadResponse:
    filename = file.filename or ""

    if not filename.lower().endswith(ALLOWED_FILE_EXTENSIONS):
        raise HTTPException(status_code=415, detail="Only .txt, .md and .pdf files are supported.")

    is_pdf = filename.lower().endswith(".pdf")
    if is_pdf:
        max_size_bytes = MAX_PDF_FILE_SIZE_BYTES
    else:
        max_size_bytes = MAX_TEXT_FILE_SIZE_BYTES

    # Read one byte more than allowed: if we get it, the file is too big.
    file_bytes = file.file.read(max_size_bytes + 1)
    if len(file_bytes) > max_size_bytes:
        max_size_megabytes = max_size_bytes // 1_000_000
        raise HTTPException(status_code=413, detail=f"File is too large (max {max_size_megabytes} MB).")

    if is_pdf:
        try:
            text = extract_text_from_pdf(file_bytes)
        except PdfReadError:
            raise HTTPException(status_code=400, detail="Could not read this PDF (is it damaged or password-protected?).")
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text found in this PDF (is it a scanned document?).")
    else:
        try:
            # "utf-8-sig" is UTF-8 that also skips the invisible marker
            # some Windows editors put at the start of a file.
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File is not readable as UTF-8 text.")
        if not text.strip():
            raise HTTPException(status_code=400, detail="File is empty.")

    stored_document = store_document(connection, embedder, filename, text)
    connection.commit()  # save the document and all its chunks together

    return UploadResponse(
        document_id=stored_document.document_id,
        filename=filename,
        chunk_count=stored_document.chunk_count,
    )


# Plain `def` for the same reason as upload: embedding and the database query block.
@app.post("/search", response_model=SearchResponse)
def search(
    search_request: SearchRequest,
    embedder: Embedder = Depends(get_embedder),
    connection: psycopg.Connection = Depends(get_database_connection),
) -> SearchResponse:
    results = search_chunks(connection, embedder, search_request.question, search_request.top_k)

    result_items: list[SearchResultItem] = []
    for result in results:
        result_items.append(
            SearchResultItem(
                filename=result.filename,
                chunk_index=result.chunk_index,
                content=result.content,
                similarity=result.similarity,
            )
        )
    return SearchResponse(results=result_items)
