from __future__ import annotations

from pathlib import Path
from typing import Any

from config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    VECTORSTORE_DIR,
)
from src.embeddings import embed_texts
from src.vector_db import _check_embedding_model, get_collection


def retrieve_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    storage_dir: Path = VECTORSTORE_DIR,
) -> list[dict[str, Any]]:
    if not question.strip():
        raise ValueError("Enter a question to search the documents.")
    if top_k <= 0:
        raise ValueError("Top K must be greater than zero.")
    if similarity_threshold is not None and not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("Similarity threshold must be between -1 and 1.")

    collection = get_collection(storage_dir)
    if not collection.count():
        return []
    _check_embedding_model(collection, embedding_model)

    query_vector = embed_texts([question], model_name=embedding_model)[0]
    matches = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    results = []
    for text, metadata, distance in zip(
        matches["documents"][0],
        matches["metadatas"][0],
        matches["distances"][0],
    ):
        similarity = 1.0 - float(distance)
        if similarity_threshold is not None and similarity < similarity_threshold:
            continue
        results.append(
            {
                "text": text,
                "metadata": metadata,
                "distance": float(distance),
                "similarity": similarity,
            }
        )
    return results
