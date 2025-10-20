"""PDF ingestion and text chunking utilities."""

import os

from chainlit import File
from loguru import logger
from PyPDF2 import PdfReader


def extract_text_from_pdf(path: str) -> str:
    """Extract all text from a PDF file.

    Args:
        path: The filesystem path to the PDF file.

    Returns:
        A single string containing the concatenated text of all pages in
        the PDF.

    Raises:
        FileNotFoundError: If the file does not exist.
        PdfReadError: If the file is not a valid PDF or is corrupted.

    Note:
        If the PDF contains no extractable text, an empty string
        is returned. This function ignores images and other non-text
        elements.
    """
    reader = PdfReader(path)
    pages_text: list[str] = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(pages_text)


def chunk_text(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    """Split a long text into overlapping chunks.

    Args:
        text: The full input string to be split.
        chunk_size: The desired length of each chunk in characters.
        chunk_overlap: The number of characters to overlap between
            consecutive chunks.

    Returns:
        A list of text segments.

    Note:
        If the input text is shorter than
        `chunk_size`, a single-element list is returned containing the
        original text.
    """
    if chunk_size <= 0:
        msg = "chunk_size must be a positive integer"
        logger.error(msg)
        raise ValueError(msg)
    if chunk_overlap >= chunk_size:
        msg = "chunk_overlap must be smaller than chunk_size"
        logger.error(msg)
        raise ValueError(msg)

    chunks: list[str] = []
    start = 0
    end = len(text)
    while start < end:
        stop = start + chunk_size
        chunk = text[start:stop]
        if chunk:
            chunks.append(chunk.strip())
        start += chunk_size - chunk_overlap
    return chunks


async def process_pdf(file: File) -> list[str]:
    """Process an uploaded PDF file into text chunks.

    Args:
        file: A Chainlit `File` object representing the uploaded
            PDF. The object must have a `path` attribute that points to
            the saved file location.

    Returns:
        A list of text chunks extracted from the PDF. The list may be
        empty if no text could be extracted.

    Raises:
        FileNotFoundError: If the temporary file does not exist.
        ValueError: If the file path is empty or not provided.
    """
    # Chainlit's File provides a `path` attribute where the file
    # contents have been saved. Validate and use it to read the file.
    if not hasattr(file, "path") or not file.path:
        msg = "Uploaded file does not have a valid 'path' attribute"
        logger.error(msg)
        raise ValueError(msg)

    pdf_path = file.path
    if not os.path.exists(pdf_path):
        msg = f"File not found: {pdf_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    # Extract full text from the PDF
    full_text = extract_text_from_pdf(pdf_path)
    if not full_text:
        return []

    # Split the text into overlapping chunks
    return chunk_text(full_text)
