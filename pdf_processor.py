"""PDF loading, text extraction, and chunking utilities."""
import hashlib
import re
import pymupdf as fitz  # PyMuPDF 2.x: module is `pymupdf`, not `fitz`/`PyMuPDF`

def extract_pages(pdf_bytes: bytes, filename: str) -> list[dict]:
    """Extract text page by page and retain source metadata."""
    pages = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_index, page in enumerate(pdf):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append({
                "text": text,
                "metadata": {
                    "source": filename,
                    "page": page_index + 1,
                },
            })

    return pages


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[dict]:
    """
    Split each page into character-based chunks.
    Each chunk keeps the original PDF filename and page number.

    Character-based splitting is a simple MVP approach. It is not
    exactly equivalent to token-based splitting.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()

        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()

            if piece:
                chunks.append({
                    "text": piece,
                    "metadata": page["metadata"].copy(),
                })

            if start + chunk_size >= len(text):
                break

    return chunks


def make_document_id(filename: str, page: int, chunk_index: int) -> str:
    """Create a stable ID for a source page/chunk."""
    raw = f"{filename}:{page}:{chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()