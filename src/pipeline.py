from __future__ import annotations

from typing import Any, Callable

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    UPLOADS_DIR,
)
from src.chunking import split_pages
from src.embeddings import embed_texts
from src.pdf_loader import create_document_id, load_pdf
from src.vector_db import add_chunks, get_document, has_document


ProgressCallback = Callable[[str, float], None]


def process_pdf_upload(
    pdf_bytes: bytes,
    file_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    document_id = create_document_id(pdf_bytes)
    if has_document(document_id):
        stored = get_document(document_id)
        if stored is None:
            raise RuntimeError("Document index changed while checking for duplicates.")
        return {**stored, "duplicate": True, "total_characters": None}

    def report(message: str, progress: float) -> None:
        if progress_callback:
            progress_callback(message, progress)

    report("Extracting text from PDF pages", 0.1)
    document = load_pdf(pdf_bytes, file_name)
    report("Splitting pages into overlapping chunks", 0.3)
    chunks = split_pages(
        document["pages"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No text chunks were created from this PDF.")

    report("Generating local embeddings", 0.5)
    embeddings = embed_texts(
        [chunk["text"] for chunk in chunks],
        model_name=embedding_model,
    )
    report("Saving vectors to persistent ChromaDB", 0.9)
    add_chunks(chunks, embeddings, model_name=embedding_model)

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        (UPLOADS_DIR / f"{document_id}.pdf").write_bytes(pdf_bytes)
    except OSError:
        from src.vector_db import delete_document

        delete_document(document_id)
        raise

    report("Document is ready", 1.0)
    return {
        "document_id": document_id,
        "document_name": file_name,
        "page_count": document["page_count"],
        "chunk_count": len(chunks),
        "total_characters": document["total_characters"],
        "duplicate": False,
    }
