"""Getting the text out of a PDF.

A PDF doesn't store plain text: it stores instructions like "draw these letters
at these positions on page 3". pypdf reads those instructions and gives us the text.

Scanned PDFs (photos of paper) contain images, not text, so this returns an
empty string for them. Reading those would need OCR, which we don't do yet.
"""

from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Return the text of all pages, with an empty line between pages.

    Raises pypdf.errors.PdfReadError if the bytes are not a readable PDF.
    """
    # PdfReader expects a file, so we wrap the bytes in an in-memory "file".
    reader = PdfReader(BytesIO(pdf_bytes))

    page_texts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        page_texts.append(page_text)

    return "\n\n".join(page_texts)
