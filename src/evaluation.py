from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from config import DEFAULT_EMBEDDING_MODEL, VECTORSTORE_DIR
from src.retrieval import retrieve_chunks


def hit_rate_at_k(
    retrieved_chunks: Sequence[Mapping[str, Any]],
    relevant_text: str,
    k: int,
) -> int:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not relevant_text.strip():
        raise ValueError("Relevant text must not be empty.")

    phrase = relevant_text.casefold()
    return int(
        any(phrase in str(chunk["text"]).casefold() for chunk in retrieved_chunks[:k])
    )


def evaluate_retrieval(
    test_cases: Sequence[Mapping[str, str]],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    storage_dir: Path = VECTORSTORE_DIR,
) -> dict[str, Any]:
    if not test_cases:
        raise ValueError("Add at least one evaluation question and relevant phrase.")

    per_question = []
    for test_case in test_cases:
        question = test_case["question"].strip()
        relevant_text = test_case["relevant_text"].strip()
        if not question:
            raise ValueError("Evaluation questions must not be empty.")

        retrieved = retrieve_chunks(
            question,
            top_k=5,
            embedding_model=embedding_model,
            similarity_threshold=None,
            storage_dir=storage_dir,
        )
        hit_at_3 = hit_rate_at_k(retrieved, relevant_text, 3)
        hit_at_5 = hit_rate_at_k(retrieved, relevant_text, 5)
        relevant_ranks = [
            rank
            for rank, chunk in enumerate(retrieved, start=1)
            if relevant_text.casefold() in str(chunk["text"]).casefold()
        ]
        sources = [
            f"{chunk['metadata']['document_name']} · page {chunk['metadata']['page']}"
            for chunk in retrieved
        ]
        per_question.append(
            {
                "question": question,
                "relevant_text": relevant_text,
                "hit_rate_at_3": hit_at_3,
                "hit_rate_at_5": hit_at_5,
                "relevant_rank": relevant_ranks[0] if relevant_ranks else None,
                "retrieved_sources": "; ".join(sources),
            }
        )

    return {
        "per_question": per_question,
        "summary": {
            "hit_rate_at_3": mean(
                result["hit_rate_at_3"] for result in per_question
            ),
            "hit_rate_at_5": mean(
                result["hit_rate_at_5"] for result in per_question
            ),
            "total_questions": len(per_question),
        },
    }
