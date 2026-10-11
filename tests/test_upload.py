from collections.abc import Iterator
from io import BytesIO

import numpy
import psycopg
import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF
from pypdf import PdfWriter

from app.dependencies import get_database_connection, get_embedder
from app.main import app
from app.rag.embeddings import EMBEDDING_DIMENSIONS
from app.rag.pdf_reader import extract_text_from_pdf

TEST_FILENAME: str = "test_upload_huurcontract.txt"
TEST_PDF_FILENAME: str = "test_upload_huurcontract.pdf"


class FakeEmbedder:
    """Stands in for the real model: instant, and always returns the same simple vector."""

    def embed_texts(self, texts: list[str]) -> list[numpy.ndarray]:
        return [numpy.full(EMBEDDING_DIMENSIONS, 0.1) for _ in texts]


@pytest.fixture
def test_client() -> Iterator[TestClient]:
    app.dependency_overrides[get_embedder] = FakeEmbedder
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def test_client_without_database(test_client: TestClient) -> TestClient:
    """For uploads that must be rejected before the database is ever used."""
    app.dependency_overrides[get_database_connection] = lambda: None
    return test_client


def upload(client: TestClient, filename: str, content: bytes):
    return client.post("/documents", files={"file": (filename, content, "text/plain")})


def test_upload_stores_document_and_chunks(
    test_client: TestClient, database_connection: psycopg.Connection
) -> None:
    text = "Huisdieren zijn toegestaan. " * 50  # 150 words -> chunks start at word 0, 45, 90

    try:
        response = upload(test_client, TEST_FILENAME, text.encode("utf-8"))

        assert response.status_code == 200
        body = response.json()
        assert body["filename"] == TEST_FILENAME
        assert body["chunk_count"] == 3

        stored_chunk_count = database_connection.execute(
            "SELECT count(*) FROM chunks WHERE document_id = %s",
            (body["document_id"],),
        ).fetchone()[0]
        assert stored_chunk_count == 3
    finally:
        # The endpoint committed for real, so clean up (chunks are deleted by CASCADE).
        database_connection.execute("DELETE FROM documents WHERE filename = %s", (TEST_FILENAME,))
        database_connection.commit()


def test_unsupported_file_type_is_rejected(test_client_without_database: TestClient) -> None:
    response = upload(test_client_without_database, "contract.docx", b"some bytes")

    assert response.status_code == 415


def test_empty_file_is_rejected(test_client_without_database: TestClient) -> None:
    response = upload(test_client_without_database, "empty.txt", b"   \n  ")

    assert response.status_code == 400


def test_too_large_file_is_rejected(test_client_without_database: TestClient) -> None:
    two_megabytes = b"a" * 2_000_000

    response = upload(test_client_without_database, "huge.txt", two_megabytes)

    assert response.status_code == 413


def test_non_text_file_is_rejected(test_client_without_database: TestClient) -> None:
    random_binary_data = bytes([0xFF, 0xFE, 0x00, 0x81])

    response = upload(test_client_without_database, "binary.txt", random_binary_data)

    assert response.status_code == 400


# ---- PDF uploads ----


def make_pdf_with_text(text: str) -> bytes:
    """Create a one-page PDF that contains real (selectable) text."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())


def make_pdf_without_text() -> bytes:
    """Create a PDF with one blank page, like a scan that has no text layer."""
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)  # A4 size in PDF units
    pdf_file = BytesIO()
    writer.write(pdf_file)
    return pdf_file.getvalue()


def test_text_is_extracted_from_pdf() -> None:
    pdf_bytes = make_pdf_with_text("Huisdieren zijn toegestaan met toestemming.")

    text = extract_text_from_pdf(pdf_bytes)

    assert "Huisdieren zijn toegestaan" in text


def test_pdf_upload_stores_chunks(
    test_client: TestClient, database_connection: psycopg.Connection
) -> None:
    pdf_bytes = make_pdf_with_text("Huisdieren zijn toegestaan met toestemming van de verhuurder.")

    try:
        response = upload(test_client, TEST_PDF_FILENAME, pdf_bytes)

        assert response.status_code == 200
        assert response.json()["chunk_count"] == 1
    finally:
        database_connection.execute("DELETE FROM documents WHERE filename = %s", (TEST_PDF_FILENAME,))
        database_connection.commit()


def test_pdf_without_text_is_rejected(test_client_without_database: TestClient) -> None:
    response = upload(test_client_without_database, "scan.pdf", make_pdf_without_text())

    assert response.status_code == 400
    assert "No text found" in response.json()["detail"]


def test_broken_pdf_is_rejected(test_client_without_database: TestClient) -> None:
    response = upload(test_client_without_database, "broken.pdf", b"this is not a pdf")

    assert response.status_code == 400
    assert "Could not read" in response.json()["detail"]
