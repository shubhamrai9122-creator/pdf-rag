from __future__ import annotations

import hashlib
from typing import Any

import pymupdf


class PDFLoadError(ValueError):
    """Raised when a PDF cannot be read or contains no extractable text."""


class PasswordProtectedPDFError(PDFLoadError):
    """Raised when a PDF requires a password."""


class ScannedPDFError(PDFLoadError):
    """Raised when a PDF has no selectable text and needs OCR."""


def create_document_id(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def load_pdf(pdf_bytes: bytes, file_name: str) -> dict[str, Any]:
    if not pdf_bytes:
        raise PDFLoadError("The uploaded PDF is empty.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise PDFLoadError(
            "This PDF could not be opened. It may be corrupted or invalid."
        ) from error

    with document:
        if document.needs_pass:
            raise PasswordProtectedPDFError(
                "This PDF is password-protected. Upload an unlocked copy."
            )

        document_id = create_document_id(pdf_bytes)
        page_count = len(document)
        pages = []
        total_characters = 0

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            total_characters += len(text)
            pages.append(
                {
                    "text": text,
                    "metadata": {
                        "document_id": document_id,
                        "document_name": file_name,
                        "page": page_number,
                        "page_count": page_count,
                    },
                }
            )

    if total_characters == 0:
        raise ScannedPDFError(
            "No selectable text was found in this PDF. It may be scanned; "
            "run OCR on it before uploading."
        )

    return {
        "document_id": document_id,
        "document_name": file_name,
        "page_count": page_count,
        "total_characters": total_characters,
        "pages": pages,
    }
