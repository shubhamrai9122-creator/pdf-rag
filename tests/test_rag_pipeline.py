import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf as fitz
from google.genai.errors import ServerError

from src.chunking import split_pages
from src.embeddings import embed_texts
from src.llm import NOT_FOUND_ANSWER, generate_answer
from src.pdf_loader import (
    PDFLoadError,
    PasswordProtectedPDFError,
    ScannedPDFError,
    load_pdf,
)
from src.pipeline import process_pdf_upload
from src.retrieval import retrieve_chunks
from src.vector_db import (
    add_chunks,
    chunk_count,
    delete_document,
    document_count,
    get_collection,
    has_document,
    list_documents,
    _client,
)


def make_pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Photosynthesis converts light into chemical energy.")
    document.new_page()
    data = document.tobytes()
    document.close()
    return data


class PDFLoaderTests(unittest.TestCase):
    def test_extracts_page_text_and_preserves_page_metadata(self) -> None:
        result = load_pdf(make_pdf(), "biology.pdf")

        self.assertEqual(result["page_count"], 2)
        self.assertGreater(result["total_characters"], 0)
        self.assertEqual(result["pages"][0]["metadata"]["page"], 1)
        self.assertEqual(result["pages"][0]["metadata"]["document_name"], "biology.pdf")
        self.assertEqual(result["pages"][1]["text"], "")

    def test_scanned_pdf_explains_ocr_requirement(self) -> None:
        scanned_pdf = fitz.open()
        scanned_pdf.new_page()
        data = scanned_pdf.tobytes()
        scanned_pdf.close()

        with self.assertRaisesRegex(ScannedPDFError, "OCR"):
            load_pdf(data, "scan.pdf")

    def test_corrupted_pdf_has_a_readable_error(self) -> None:
        with self.assertRaisesRegex(PDFLoadError, "corrupted or invalid"):
            load_pdf(b"not a PDF", "broken.pdf")

    def test_password_protected_pdf_has_a_readable_error(self) -> None:
        document = fitz.open()
        document.new_page()
        data = document.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="reader",
        )
        document.close()

        with self.assertRaises(PasswordProtectedPDFError):
            load_pdf(data, "locked.pdf")


class ChunkingTests(unittest.TestCase):
    def test_chunks_respect_size_overlap_and_source_metadata(self) -> None:
        text = "Photosynthesis uses sunlight to make food. " * 20
        pages = [
            {
                "text": text,
                "metadata": {
                    "document_id": "doc-1",
                    "document_name": "biology.pdf",
                    "page": 7,
                    "page_count": 8,
                },
            }
        ]
        chunks = split_pages(pages, chunk_size=120, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk["text"]) <= 120 for chunk in chunks))
        self.assertEqual(len({chunk["id"] for chunk in chunks}), len(chunks))
        self.assertTrue(
            all(
                chunk["metadata"]["document_id"] == "doc-1"
                and chunk["metadata"]["page"] == 7
                for chunk in chunks
            )
        )

    def test_invalid_chunk_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_pages([], chunk_size=100, chunk_overlap=100)


class EmbeddingTests(unittest.TestCase):
    @patch("src.embeddings._load_model")
    def test_generates_batches_of_local_vectors(self, load_model) -> None:
        model = MagicMock()
        model.encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        load_model.return_value = model

        vectors = embed_texts(["first", "second"], model_name="test-model")

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        model.encode.assert_called_once()

    @patch("src.embeddings._load_model")
    def test_empty_batch_does_not_load_model(self, load_model) -> None:
        self.assertEqual(embed_texts([]), [])
        load_model.assert_not_called()


class VectorDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temporary_directory.name) / "vectorstore"
        self.uploads_dir = Path(self.temporary_directory.name) / "uploads"
        _client.cache_clear()

    def tearDown(self) -> None:
        _client.cache_clear()
        self.temporary_directory.cleanup()

    def test_upsert_listing_search_and_deletion(self) -> None:
        chunks = [
            {
                "id": "chunk-a",
                "text": "first passage",
                "metadata": {
                    "document_id": "doc-a",
                    "document_name": "first.pdf",
                    "page": 2,
                    "page_count": 3,
                    "chunk_index": 0,
                },
            }
        ]
        add_chunks(chunks, [[1.0, 0.0]], "test-model", self.storage_dir)
        add_chunks(chunks, [[1.0, 0.0]], "test-model", self.storage_dir)

        collection = get_collection(self.storage_dir)
        self.assertEqual(collection.count(), 1)
        self.assertTrue(has_document("doc-a", self.storage_dir))
        self.assertEqual(document_count(self.storage_dir), 1)
        self.assertEqual(chunk_count(self.storage_dir), 1)
        self.assertEqual(list_documents(self.storage_dir)[0]["page_count"], 3)

        self.uploads_dir.mkdir()
        (self.uploads_dir / "doc-a.pdf").write_bytes(b"pdf")
        deleted = delete_document(
            "doc-a",
            storage_dir=self.storage_dir,
            uploads_dir=self.uploads_dir,
        )
        self.assertEqual(deleted, 1)
        self.assertFalse(has_document("doc-a", self.storage_dir))
        self.assertFalse((self.uploads_dir / "doc-a.pdf").exists())

    def test_prevents_querying_vectors_with_a_different_model(self) -> None:
        chunk = {
            "id": "chunk-a",
            "text": "first passage",
            "metadata": {
                "document_id": "doc-a",
                "document_name": "first.pdf",
                "page": 1,
                "page_count": 1,
                "chunk_index": 0,
            },
        }
        add_chunks([chunk], [[1.0, 0.0]], "model-a", self.storage_dir)

        with patch("src.retrieval.embed_texts", return_value=[[1.0, 0.0]]):
            with self.assertRaisesRegex(ValueError, "different embedding model"):
                retrieve_chunks(
                    "question",
                    embedding_model="model-b",
                    storage_dir=self.storage_dir,
                )


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temporary_directory.name) / "vectorstore"
        _client.cache_clear()

    def tearDown(self) -> None:
        _client.cache_clear()
        self.temporary_directory.cleanup()

    def test_semantic_search_ranks_matching_vector_and_applies_threshold(self) -> None:
        chunks = [
            {
                "id": "match",
                "text": "matching passage",
                "metadata": {
                    "document_id": "doc-a",
                    "document_name": "a.pdf",
                    "page": 1,
                    "page_count": 1,
                    "chunk_index": 0,
                },
            },
            {
                "id": "other",
                "text": "unrelated passage",
                "metadata": {
                    "document_id": "doc-b",
                    "document_name": "b.pdf",
                    "page": 2,
                    "page_count": 2,
                    "chunk_index": 0,
                },
            },
        ]
        add_chunks(
            chunks,
            [[1.0, 0.0], [0.0, 1.0]],
            "test-model",
            self.storage_dir,
        )

        with patch("src.retrieval.embed_texts", return_value=[[1.0, 0.0]]):
            results = retrieve_chunks(
                "matching question",
                top_k=2,
                embedding_model="test-model",
                similarity_threshold=0.8,
                storage_dir=self.storage_dir,
            )

        self.assertEqual([result["metadata"]["document_name"] for result in results], ["a.pdf"])
        self.assertGreaterEqual(results[0]["similarity"], 0.8)
        self.assertEqual(results[0]["metadata"]["page"], 1)


class LLMTests(unittest.TestCase):
    def test_no_context_returns_without_an_api_key(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            result = generate_answer("question", [])

        self.assertEqual(result, {"answer": NOT_FOUND_ANSWER, "sources": []})

    def test_missing_api_key_is_reported(self) -> None:
        context = [
            {
                "text": "The answer is in this passage.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            }
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY is missing"):
                generate_answer("question", context)

    @patch("src.llm._get_client")
    def test_answer_sources_are_built_from_retrieved_metadata(self, get_client) -> None:
        get_client.return_value.models.generate_content.return_value = SimpleNamespace(
            text="Grounded answer."
        )
        context = [
            {
                "text": "Passage one.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            },
            {
                "text": "Another passage from the same page.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            },
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            result = generate_answer("question", context, model_name="test-model")

        self.assertEqual(result["answer"], "Grounded answer.")
        self.assertEqual(
            result["sources"],
            [{"document_name": "source.pdf", "page": 4}],
        )
        get_client.return_value.models.generate_content.assert_called_once()

    @patch("src.llm._get_client")
    def test_default_model_is_passed_to_gemini(self, get_client) -> None:
        from config import DEFAULT_GEMINI_MODEL

        get_client.return_value.models.generate_content.return_value = SimpleNamespace(
            text="Grounded answer."
        )
        context = [
            {
                "text": "Passage one.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            }
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            generate_answer("question", context)

        self.assertEqual(
            get_client.return_value.models.generate_content.call_args.kwargs["model"],
            DEFAULT_GEMINI_MODEL,
        )

    @patch("src.llm.time.sleep")
    @patch("src.llm._get_client")
    def test_temporary_unavailable_error_is_retried(
        self, get_client, sleep
    ) -> None:
        get_client.return_value.models.generate_content.side_effect = [
            ServerError(503, {"error": {"status": "UNAVAILABLE"}}),
            SimpleNamespace(text="Grounded answer."),
        ]
        context = [
            {
                "text": "Passage one.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            }
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            result = generate_answer("question", context)

        self.assertEqual(result["answer"], "Grounded answer.")
        self.assertEqual(
            get_client.return_value.models.generate_content.call_count, 2
        )
        sleep.assert_called_once_with(1)

    @patch("src.llm.time.sleep")
    @patch("src.llm._get_client")
    def test_non_503_api_errors_are_not_retried(self, get_client, sleep) -> None:
        get_client.return_value.models.generate_content.side_effect = ServerError(
            500, {"error": {"status": "INTERNAL"}}
        )
        context = [
            {
                "text": "Passage one.",
                "metadata": {"document_name": "source.pdf", "page": 4},
            }
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(ServerError):
                generate_answer("question", context)

        get_client.return_value.models.generate_content.assert_called_once()
        sleep.assert_not_called()

    @patch("src.llm.genai.Client")
    def test_gemini_client_is_reused_between_requests(self, mock_client) -> None:
        from src.llm import _get_client

        _get_client.cache_clear()
        try:
            first = _get_client("test-key")
            second = _get_client("test-key")
        finally:
            _get_client.cache_clear()

        self.assertIs(first, second)
        mock_client.assert_called_once_with(api_key="test-key")


class PipelineTests(unittest.TestCase):
    @patch("src.pipeline.embed_texts")
    @patch("src.pipeline.split_pages")
    @patch("src.pipeline.load_pdf")
    @patch("src.pipeline.has_document", return_value=True)
    @patch("src.pipeline.get_document")
    def test_duplicate_upload_skips_extraction_and_embedding(
        self,
        get_document_mock,
        has_document_mock,
        load_pdf_mock,
        split_pages_mock,
        embed_texts_mock,
    ) -> None:
        get_document_mock.return_value = {
            "document_id": "existing",
            "document_name": "already.pdf",
            "page_count": 2,
            "chunk_count": 3,
        }

        result = process_pdf_upload(b"same document", "copy.pdf")

        self.assertTrue(result["duplicate"])
        self.assertEqual(result["document_name"], "already.pdf")
        has_document_mock.assert_called_once()
        load_pdf_mock.assert_not_called()
        split_pages_mock.assert_not_called()
        embed_texts_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
