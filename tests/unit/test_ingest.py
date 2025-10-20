from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from app.ingest import chunk_text, extract_text_from_pdf, process_pdf


def test_chunk_text_basic() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_text(text, chunk_size=10, chunk_overlap=2)
    # Expect chunks: [abcdefghij, ijklmnopqr, qrstuvwxyz]
    assert chunks == ["abcdefghij", "ijklmnopqr", "qrstuvwxyz", "yz"]


def test_extract_text_from_pdf(tmp_path: Path) -> None:
    # Create a minimal PDF with known text using reportlab if available; if
    # not, skip the test. PyPDF2 does not support text creation by
    # itself. As a fallback, create a blank PDF and assert extraction
    # returns empty string.
    pdf_path = tmp_path / "sample.pdf"
    # Create a PDF with reportlab containing known text
    c = canvas.Canvas(str(pdf_path))
    test_text = "Hello PDF!"
    c.drawString(100, 750, test_text)
    c.save()
    extracted = extract_text_from_pdf(str(pdf_path))
    # PyPDF2 extraction may insert newline, so use in substring check
    assert test_text in extracted


@pytest.mark.asyncio
async def test_process_pdf(tmp_path: Path) -> None:
    # Create a dummy PDF with text using reportlab if available; otherwise
    # use blank PDF and expect empty chunks.
    pdf_path = tmp_path / "dummy.pdf"
    c = canvas.Canvas(str(pdf_path))
    test_text = "This is a test document for ingestion."
    c.drawString(100, 750, test_text)
    c.save()

    class Dummy:
        path = str(pdf_path)

    chunks = await process_pdf(Dummy())  # type: ignore[arg-type]
    assert any(test_text in chunk for chunk in chunks)
