from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any, Sequence

from dotenv import load_dotenv
from google import genai

from config import DEFAULT_GEMINI_MODEL


load_dotenv()

NOT_FOUND_ANSWER = "I could not find that information in the uploaded documents."
MAX_GENERATION_ATTEMPTS = 3


@lru_cache(maxsize=2)
def _get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def generate_answer(
    question: str,
    retrieved_chunks: Sequence[dict[str, Any]],
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    if not retrieved_chunks:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your key."
        )

    context_parts = []
    sources = []
    seen_sources = set()
    for chunk in retrieved_chunks:
        metadata = chunk["metadata"]
        source = {
            "document_name": metadata["document_name"],
            "page": int(metadata["page"]),
        }
        context_parts.append(
            f"[Source: {source['document_name']}, page {source['page']}]\n"
            f"{chunk['text']}"
        )
        source_key = (source["document_name"], source["page"])
        if source_key not in seen_sources:
            sources.append(source)
            seen_sources.add(source_key)

    prompt = f"""You are a careful document question-answering assistant.
Answer accurately and prefer simple explanations. Use only the context below.
If the context does not contain enough information, say that you could not find
the answer in the uploaded documents. Distinguish facts from uncertainty. Never
invent facts, page numbers, document names, or citations. The source labels are
provided by the application; do not create additional citations.

CONTEXT:
{chr(10).join(context_parts)}

QUESTION:
{question}

ANSWER:"""

    client = _get_client(api_key)
    for attempt in range(MAX_GENERATION_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            break
        except genai.errors.APIError as error:
            if error.code != 503 or attempt + 1 == MAX_GENERATION_ATTEMPTS:
                raise
            time.sleep(2**attempt)

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return {"answer": response.text.strip(), "sources": sources}
