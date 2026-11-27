from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.config import Settings

from config import COLLECTION_NAME, UPLOADS_DIR, VECTORSTORE_DIR


class EmbeddingModelMismatchError(ValueError):
    """Raised when stored vectors were built with a different embedding model."""


@lru_cache(maxsize=4)
def _client(storage_dir: str) -> chromadb.ClientAPI:
    Path(storage_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=storage_dir,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(
    storage_dir: Path = VECTORSTORE_DIR,
    collection_name: str = COLLECTION_NAME,
):
    return _client(str(storage_dir)).get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _check_embedding_model(collection: Any, model_name: str) -> None:
    records = collection.get(limit=1, include=["metadatas"])
    stored_metadata = (records["metadatas"] or [{}])[0]
    stored_model = stored_metadata.get("embedding_model")
    if records["ids"] and stored_model and stored_model != model_name:
        raise EmbeddingModelMismatchError(
            "This vector store uses a different embedding model. Select the "
            "original model or delete the stored documents before changing models."
        )


def add_chunks(
    chunks: Sequence[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    model_name: str,
    storage_dir: Path = VECTORSTORE_DIR,
) -> int:
    if not chunks:
        raise ValueError("There are no chunks to store.")
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding.")

    collection = get_collection(storage_dir)
    _check_embedding_model(collection, model_name)
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=[list(vector) for vector in embeddings],
        metadatas=[
            {**chunk["metadata"], "embedding_model": model_name}
            for chunk in chunks
        ],
    )
    return len(chunks)


def has_document(
    document_id: str,
    storage_dir: Path = VECTORSTORE_DIR,
) -> bool:
    collection = get_collection(storage_dir)
    matches = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    return bool(matches["ids"])


def list_documents(storage_dir: Path = VECTORSTORE_DIR) -> list[dict[str, Any]]:
    collection = get_collection(storage_dir)
    records = collection.get(include=["metadatas"])
    documents: dict[str, dict[str, Any]] = {}

    for metadata in records["metadatas"] or []:
        document_id = metadata["document_id"]
        record = documents.setdefault(
            document_id,
            {
                "document_id": document_id,
                "document_name": metadata["document_name"],
                "page_count": metadata["page_count"],
                "chunk_count": 0,
            },
        )
        record["chunk_count"] += 1

    return sorted(
        documents.values(),
        key=lambda document: document["document_name"].casefold(),
    )


def get_document(
    document_id: str,
    storage_dir: Path = VECTORSTORE_DIR,
) -> dict[str, Any] | None:
    for document in list_documents(storage_dir):
        if document["document_id"] == document_id:
            return document
    return None


def delete_document(
    document_id: str,
    storage_dir: Path = VECTORSTORE_DIR,
    uploads_dir: Path = UPLOADS_DIR,
) -> int:
    collection = get_collection(storage_dir)
    matches = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )
    ids = matches["ids"]
    if ids:
        collection.delete(ids=ids)

    upload_path = uploads_dir / f"{document_id}.pdf"
    upload_path.unlink(missing_ok=True)
    return len(ids)


def document_count(storage_dir: Path = VECTORSTORE_DIR) -> int:
    return len(list_documents(storage_dir))


def chunk_count(storage_dir: Path = VECTORSTORE_DIR) -> int:
    return get_collection(storage_dir).count()


def get_embedding_model(storage_dir: Path = VECTORSTORE_DIR) -> str | None:
    collection = get_collection(storage_dir)
    if not collection.count():
        return None
    records = collection.get(limit=1, include=["metadatas"])
    metadata = (records["metadatas"] or [{}])[0]
    return metadata.get("embedding_model")
