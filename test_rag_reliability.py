
import unittest
from unittest.mock import MagicMock

from rag import retrieve_policy, generate_answer


class TestRAGRetrieval(unittest.TestCase):

    def setUp(self):
        self.collection = MagicMock()

    def test_retrieves_relevant_documents(self):
        self.collection.query.return_value = {
            "documents": [["Return within 30 days.", "Damaged items can be returned."]],
            "distances": [[0.5, 1.0]]
        }

        result = retrieve_policy(self.collection, "Return policy")

        self.assertEqual(len(result), 2)

    def test_filters_irrelevant_documents(self):
        self.collection.query.return_value = {
            "documents": [["Return within 30 days.", "Unrelated policy."]],
            "distances": [[0.5, 2.0]]
        }

        result = retrieve_policy(self.collection, "Return policy")

        self.assertEqual(result, ["Return within 30 days."])

    def test_returns_empty_when_no_relevant_documents(self):
        self.collection.query.return_value = {
            "documents": [["Unrelated policy."]],
            "distances": [[2.0]]
        }

        result = retrieve_policy(self.collection, "Weather")

        self.assertEqual(result, [])

    def test_handles_empty_retrieval(self):
        self.collection.query.return_value = {
            "documents": [[]],
            "distances": [[]]
        }

        result = retrieve_policy(self.collection, "Unknown question")

        self.assertEqual(result, [])

    def test_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            retrieve_policy(self.collection, "")

    def test_handles_retrieval_failure(self):
        self.collection.query.side_effect = RuntimeError("Database unavailable")

        with self.assertRaises(RuntimeError):
            retrieve_policy(self.collection, "Return policy")


class TestRAGGeneration(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()

    def test_generates_answer_successfully(self):
        self.client.models.generate_content.return_value.text = (
            "Customers can return products within 30 days."
        )

        result = generate_answer(
            self.client,
            "What is the return period?",
            ["Customers can return products within 30 days."]
        )

        self.assertIn("30 days", result)

    def test_rejects_empty_policy_context(self):
        with self.assertRaises(ValueError):
            generate_answer(self.client, "Return policy", [])

        self.client.models.generate_content.assert_not_called()

    def test_rejects_empty_gemini_response(self):
        self.client.models.generate_content.return_value.text = ""

        with self.assertRaises(ValueError):
            generate_answer(
                self.client,
                "Return policy",
                ["Customers can return products within 30 days."]
            )

    def test_handles_gemini_generation_failure(self):
        self.client.models.generate_content.side_effect = RuntimeError(
            "Gemini unavailable"
        )

        with self.assertRaises(RuntimeError):
            generate_answer(
                self.client,
                "Return policy",
                ["Customers can return products within 30 days."]
            )


if __name__ == "__main__":
    unittest.main()
