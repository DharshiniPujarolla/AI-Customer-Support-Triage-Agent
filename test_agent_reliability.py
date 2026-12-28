from types import SimpleNamespace
import io
import os
import unittest
from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors, types

import classifier
import main


def make_candidate_response(
    text=None,
    function_calls=None,
    candidates=None,
):
    """Build a minimal response object matching google-genai response fields."""
    if candidates is None:
        parts = []
        if text is not None:
            parts.append(types.Part.from_text(text=text))
        candidates = [
            SimpleNamespace(
                content=types.Content(role="model", parts=parts)
            )
        ]

    return SimpleNamespace(
        text=text,
        function_calls=function_calls,
        candidates=candidates,
    )


class TestClassifierReliability(unittest.TestCase):
    def test_valid_classification_preserves_phase1_categories(self):
        for category in ("URGENT", "NORMAL", "LOW", "SPAM"):
            with self.subTest(category=category):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = make_candidate_response(
                    text=f'{{"category": "{category}", "reason": "Test reason"}}'
                )

                result = classifier.classify_message(mock_client, "Test message")
                self.assertEqual(result.category, category)
                self.assertEqual(result.reason, "Test reason")

    def test_empty_or_missing_response_text_raises_value_error(self):
        for bad_text in (None, "", "   "):
            with self.subTest(bad_text=bad_text):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = make_candidate_response(
                    text=bad_text
                )

                with patch("classifier.time.sleep") as mock_sleep:
                    with self.assertRaises(ValueError):
                        classifier.classify_message(mock_client, "Where is my order?")

                mock_sleep.assert_not_called()
                self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_invalid_json_and_schema_data_are_not_retried(self):
        invalid_payloads = [
            "not valid json",
            "{}",
            '{"category": "UNKNOWN", "reason": "Invalid category"}',
            '{"category": "NORMAL", "reason": ""}',
        ]

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = make_candidate_response(
                    text=payload
                )

                with patch("classifier.time.sleep") as mock_sleep:
                    with self.assertRaises(ValueError):
                        classifier.classify_message(mock_client, "Check order 1024")

                mock_sleep.assert_not_called()
                self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_missing_candidates_or_content_in_classification(self):
        bad_responses = [
            make_candidate_response(text=None, candidates=[]),
            SimpleNamespace(text=None, candidates=None),
            make_candidate_response(
                text=None,
                candidates=[SimpleNamespace(content=None)],
            ),
        ]

        for response in bad_responses:
            with self.subTest(response=response):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = response

                with self.assertRaises(ValueError):
                    classifier.classify_message(mock_client, "Hello")

    def test_retries_transient_errors_with_exponential_backoff(self):
        transient_errors = [
            errors.ServerError(
                503,
                {"error": {"code": 503, "message": "Unavailable", "status": "UNAVAILABLE"}},
            ),
            httpx.ReadTimeout("Request timed out"),
        ]
        success_response = make_candidate_response(
            text='{"category": "NORMAL", "reason": "Order status question"}'
        )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            *transient_errors,
            success_response,
        ]

        with patch("classifier.time.sleep") as mock_sleep:
            result = classifier.classify_message(mock_client, "Track order 1024")

        self.assertEqual(result.category, "NORMAL")
        self.assertEqual(mock_client.models.generate_content.call_count, 3)
        self.assertEqual([call.args[0] for call in mock_sleep.call_args_list], [0.5, 1.0])

    def test_bounded_retries_stop_on_rate_limit_and_network_errors(self):
        retryable_failures = [
            errors.ClientError(
                429,
                {"error": {"code": 429, "message": "Rate limit", "status": "RESOURCE_EXHAUSTED"}},
            ),
            httpx.ConnectError("Connection reset"),
        ]

        for failure in retryable_failures:
            with self.subTest(failure=type(failure).__name__):
                mock_client = MagicMock()
                mock_client.models.generate_content.side_effect = failure

                with patch("classifier.time.sleep") as mock_sleep:
                    with self.assertRaises(RuntimeError):
                        classifier.classify_message(mock_client, "Track order 1024")

                self.assertEqual(
                    mock_client.models.generate_content.call_count,
                    classifier.MAX_RETRIES + 1,
                )
                self.assertEqual(mock_sleep.call_count, classifier.MAX_RETRIES)

    def test_no_retry_on_authentication_failure_and_redacts_secrets(self):
        fake_secret = "AIzaSyTestFakeSecretKey1234567890"
        auth_error = errors.ClientError(
            401,
            {
                "error": {
                    "code": 401,
                    "message": f"API key not valid: {fake_secret}",
                    "status": "UNAUTHENTICATED",
                }
            },
        )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = auth_error

        with patch.dict(os.environ, {"GEMINI_API_KEY": fake_secret}):
            with patch("classifier.time.sleep") as mock_sleep:
                with self.assertRaises(RuntimeError) as ctx:
                    classifier.classify_message(mock_client, "Track order 1024")

        mock_sleep.assert_not_called()
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertNotIn(fake_secret, str(ctx.exception))
        self.assertIn("authentication", str(ctx.exception).lower())


class TestToolExecutionSafety(unittest.TestCase):
    def test_rejects_unknown_tool(self):
        with self.assertRaises(ValueError):
            main.execute_registered_tool("delete_order", {"order_id": 1024})

    def test_rejects_missing_and_extra_arguments(self):
        with self.assertRaises(ValueError):
            main.execute_registered_tool("get_order_status", {})

        with self.assertRaises(ValueError):
            main.execute_registered_tool("get_order_status", None)

        with self.assertRaises(ValueError):
            main.execute_registered_tool("refund_calculation", {"amount": 100})

        with self.assertRaises(ValueError):
            main.execute_registered_tool(
                "get_order_status",
                {"order_id": 1024, "extra": "unexpected"},
            )

    def test_rejects_invalid_argument_types_including_bool(self):
        with self.assertRaises(ValueError):
            main.execute_registered_tool("get_order_status", {"order_id": True})

        with self.assertRaises(ValueError):
            main.execute_registered_tool("get_order_status", {"order_id": "1024"})

        with self.assertRaises(ValueError):
            main.execute_registered_tool(
                "refund_calculation",
                {"amount": False, "deduction": 10},
            )

        with self.assertRaises(ValueError):
            main.execute_registered_tool(
                "refund_calculation",
                {"amount": 100, "deduction": True},
            )

        with self.assertRaises(ValueError):
            main.execute_registered_tool(
                "refund_calculation",
                {"amount": float("nan"), "deduction": 10},
            )

    def test_handles_tool_exceptions_and_empty_results(self):
        broken_tool = MagicMock(side_effect=RuntimeError("Database down"))
        empty_string_tool = MagicMock(return_value="   ")
        none_tool = MagicMock(return_value=None)

        with patch.dict(
            main.TOOL_REGISTRY,
            {
                "broken_tool": {"function": broken_tool, "required_args": {"order_id": int}},
                "empty_tool": {"function": empty_string_tool, "required_args": {"order_id": int}},
                "none_tool": {"function": none_tool, "required_args": {"order_id": int}},
            },
        ):
            with self.assertRaises(RuntimeError):
                main.execute_registered_tool("broken_tool", {"order_id": 1024})

            with self.assertRaises(ValueError):
                main.execute_registered_tool("empty_tool", {"order_id": 1024})

            with self.assertRaises(ValueError):
                main.execute_registered_tool("none_tool", {"order_id": 1024})

    def test_valid_tools_and_zero_refund_succeed(self):
        self.assertEqual(
            main.execute_registered_tool("get_order_status", {"order_id": 1024}),
            "Shipped",
        )
        self.assertEqual(
            main.execute_registered_tool("order_eligibility_status", {"order_id": 1025}),
            "Eligible for return, subject to the return policy.",
        )
        self.assertEqual(
            main.execute_registered_tool(
                "refund_calculation",
                {"amount": 100, "deduction": 100},
            ),
            0,
        )


class TestHandleOrderStatusAndMainFlow(unittest.TestCase):
    def test_missing_or_empty_function_calls_returns_none_for_rag_fallback(self):
        for fn_calls in (None, []):
            with self.subTest(fn_calls=fn_calls):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = make_candidate_response(
                    text="General policy question",
                    function_calls=fn_calls,
                )

                result = main.handle_order_status_request(
                    mock_client,
                    "What is your return window?",
                )
                self.assertIsNone(result)

    def test_missing_candidates_on_initial_response_raises_value_error(self):
        for bad_candidates in ([], None, [SimpleNamespace(content=None)]):
            with self.subTest(bad_candidates=bad_candidates):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = SimpleNamespace(
                    candidates=bad_candidates,
                    function_calls=None,
                    text=None,
                )

                with self.assertRaises(ValueError):
                    main.handle_order_status_request(mock_client, "Check order 1024")

    def test_empty_final_response_or_missing_final_candidates_raises_value_error(self):
        function_call = SimpleNamespace(name="get_order_status", args={"order_id": 1024})
        first_response = make_candidate_response(function_calls=[function_call])

        bad_final_responses = [
            make_candidate_response(text=None),
            make_candidate_response(text="   "),
            SimpleNamespace(candidates=[], text=None),
            SimpleNamespace(candidates=[SimpleNamespace(content=None)], text=None),
        ]

        for final_response in bad_final_responses:
            with self.subTest(final_response=final_response):
                mock_client = MagicMock()
                mock_client.models.generate_content.side_effect = [
                    first_response,
                    final_response,
                ]

                with self.assertRaises(ValueError):
                    main.handle_order_status_request(
                        mock_client,
                        "What is the status of order 1024?",
                    )

    def test_tool_flow_retries_final_gemini_call_and_succeeds(self):
        function_call = SimpleNamespace(name="get_order_status", args={"order_id": 1024})
        first_response = make_candidate_response(function_calls=[function_call])
        final_response = make_candidate_response(text="Order 1024 is Shipped.")

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            first_response,
            errors.ServerError(
                500,
                {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}},
            ),
            final_response,
        ]

        with patch("classifier.time.sleep") as mock_sleep:
            answer = main.handle_order_status_request(
                mock_client,
                "Check order 1024",
            )

        self.assertEqual(answer, "Order 1024 is Shipped.")
        self.assertEqual(mock_client.models.generate_content.call_count, 3)
        mock_sleep.assert_called_once_with(0.5)

    def test_main_handles_tool_exception_without_crashing_or_claiming_success(self):
        fake_secret = "AIzaSySecretForMainTest987654321"
        mock_client = MagicMock()

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": fake_secret}),
            patch.object(main, "client", mock_client),
            patch(
                "main.classify_message",
                return_value=SimpleNamespace(category="NORMAL", reason="Order check"),
            ),
            patch(
                "main.handle_order_status_request",
                side_effect=RuntimeError(
                    f"Tool 'get_order_status' execution failed: {fake_secret}"
                ),
            ),
            patch("main.retrieve_policy") as mock_retrieve,
            patch("builtins.input", return_value="Check order 1024"),
            patch("sys.stdout", new_callable=io.StringIO) as stdout_buf,
        ):
            main.main()

        output = stdout_buf.getvalue()
        mock_retrieve.assert_not_called()
        self.assertIn("Request failed:", output)
        self.assertNotIn("Answer:", output)
        self.assertNotIn(fake_secret, output)

    def test_main_preserves_phase1_rag_fallback(self):
        mock_client = MagicMock()

        with (
            patch.object(main, "client", mock_client),
            patch(
                "main.classify_message",
                return_value=SimpleNamespace(category="NORMAL", reason="Policy question"),
            ),
            patch("main.handle_order_status_request", return_value=None),
            patch("main.retrieve_policy", return_value=["Customers can return products within 30 days."]),
            patch("main.generate_answer", return_value="You can return products within 30 days."),
            patch("builtins.input", return_value="What is the return policy?"),
            patch("sys.stdout", new_callable=io.StringIO) as stdout_buf,
        ):
            main.main()

        output = stdout_buf.getvalue()
        self.assertIn("Category: NORMAL", output)
        self.assertIn("Answer: You can return products within 30 days.", output)

    def test_main_preserves_urgent_low_spam_and_empty_input(self):
        cases = [
            ("URGENT", "Action: Handle as a security incident."),
            ("LOW", "Action: Send a simple response."),
            ("SPAM", "Action: Flag this message as spam."),
        ]

        for category, expected_output in cases:
            with self.subTest(category=category):
                mock_client = MagicMock()
                with (
                    patch.object(main, "client", mock_client),
                    patch(
                        "main.classify_message",
                        return_value=SimpleNamespace(category=category, reason="Test"),
                    ),
                    patch("builtins.input", return_value="Sample input"),
                    patch("sys.stdout", new_callable=io.StringIO) as stdout_buf,
                ):
                    main.main()

                self.assertIn(expected_output, stdout_buf.getvalue())

        with (
            patch("builtins.input", return_value="   "),
            patch("sys.stdout", new_callable=io.StringIO) as stdout_buf,
        ):
            main.main()

        self.assertIn("Please enter an appropriate message.", stdout_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
