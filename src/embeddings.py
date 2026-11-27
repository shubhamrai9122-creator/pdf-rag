from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

from config import DEFAULT_EMBEDDING_MODEL


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model cannot load or encode text."""


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name)
    except (OSError, RuntimeError, ValueError) as error:
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}': {error}"
        ) from error


def embed_texts(
    texts: Sequence[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> list[list[float]]:
    if not texts:
        return []
    if batch_size <= 0:
        raise ValueError("Embedding batch size must be greater than zero.")

    try:
        vectors = _load_model(model_name).encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise EmbeddingError(f"Could not generate embeddings: {error}") from error

    return vectors.tolist()
