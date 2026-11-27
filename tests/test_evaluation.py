import unittest
from unittest.mock import patch

from src.evaluation import evaluate_retrieval, hit_rate_at_k


def chunk(text: str, page: int = 1) -> dict:
    return {
        "text": text,
        "metadata": {"document_name": "sample.pdf", "page": page},
    }


class HitRateTests(unittest.TestCase):
    def test_hit_rate_checks_only_the_requested_top_k(self) -> None:
        retrieved = [
            chunk("first result"),
            chunk("second result"),
            chunk("relevant phrase"),
        ]

        self.assertEqual(hit_rate_at_k(retrieved, "relevant phrase", 2), 0)
        self.assertEqual(hit_rate_at_k(retrieved, "RELEVANT PHRASE", 3), 1)

    def test_empty_relevant_phrase_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            hit_rate_at_k([chunk("result")], "", 3)

    @patch(
        "src.evaluation.retrieve_chunks",
        side_effect=[
            [
                chunk("first"),
                chunk("second"),
                chunk("target phrase", page=3),
                chunk("fourth"),
                chunk("target phrase", page=5),
            ],
            [
                chunk("first"),
                chunk("second"),
                chunk("third"),
                chunk("fourth"),
                chunk("target phrase", page=5),
            ],
        ],
    )
    def test_evaluation_displays_per_question_and_aggregate_rates(
        self, mock_retrieve
    ) -> None:
        result = evaluate_retrieval(
            [
                {"question": "Question one", "relevant_text": "target phrase"},
                {"question": "Question two", "relevant_text": "target phrase"},
            ]
        )

        self.assertEqual(result["per_question"][0]["hit_rate_at_3"], 1)
        self.assertEqual(result["per_question"][1]["hit_rate_at_3"], 0)
        self.assertEqual(result["per_question"][1]["hit_rate_at_5"], 1)
        self.assertEqual(result["summary"]["hit_rate_at_3"], 0.5)
        self.assertEqual(result["summary"]["hit_rate_at_5"], 1.0)
        self.assertEqual(result["summary"]["total_questions"], 2)
        self.assertEqual(mock_retrieve.call_count, 2)


if __name__ == "__main__":
    unittest.main()
