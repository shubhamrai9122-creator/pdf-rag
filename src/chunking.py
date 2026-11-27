from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def split_pages(
    pages: Sequence[Mapping[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    chunks = []

    for page in pages:
        text = str(page["text"]).strip()
        if not text:
            continue

        metadata = dict(page["metadata"])
        for chunk_index, chunk_text in enumerate(splitter.split_text(text)):
            chunk_id = hashlib.sha256(
                (
                    f"{metadata['document_id']}:{metadata['page']}:"
                    f"{chunk_index}:{chunk_text}"
                ).encode("utf-8")
            ).hexdigest()
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                    },
                }
            )
    return chunks
