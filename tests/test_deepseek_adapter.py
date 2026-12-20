"""Offline contract tests for the optional DeepSeek LangChain adapter."""
import os
import unittest
from unittest.mock import Mock, patch

import backend
import pandas as pd


class DeepSeekAdapterTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"ATLAS_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "test-only"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_chain_sends_system_and_question_and_returns_text(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Grounded answer"}}]}
        with patch.object(backend.requests, "post", return_value=response) as post:
            result = backend._invoke_atlas_model("Use supplied facts", "What happened?")
        self.assertEqual(result, "Grounded answer")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.deepseek.com/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "deepseek-flash")
        self.assertEqual(kwargs["json"]["messages"], [{"role": "system", "content": "Use supplied facts"},
                                                     {"role": "user", "content": "What happened?"}])
        self.assertGreater(kwargs["timeout"], 0)
        response.raise_for_status.assert_called_once()

    def test_empty_response_is_rejected(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": " "}}]}
        with patch.object(backend.requests, "post", return_value=response), self.assertRaises(ValueError):
            backend._invoke_atlas_model("system", "question")

    def test_missing_key_does_not_make_request(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), patch.object(backend.requests, "post") as post:
            self.assertIn("DEEPSEEK_API_KEY", backend._missing_model_config())
            with self.assertRaises(ValueError):
                backend._invoke_atlas_model("system", "question")
        post.assert_not_called()

    def test_selected_provider_connectivity_uses_real_adapter(self):
        with patch.object(backend, "_invoke_atlas_model", return_value="Atlas AI connection OK") as invoke:
            result = backend.test_active_model_connectivity()
        self.assertEqual(result, (True, "DeepSeek API responded successfully."))
        invoke.assert_called_once()

    def test_selected_provider_connectivity_reports_timeout(self):
        import requests
        with patch.object(backend, "_invoke_atlas_model", side_effect=requests.Timeout("test timeout")):
            ok, message = backend.test_active_model_connectivity()
        self.assertFalse(ok)
        self.assertIn("timed out", message)

    def test_http_errors_are_distinguished(self):
        for status in (401, 429):
            with self.subTest(status=status):
                error = Exception()
                error.response = Mock(status_code=status)
                self.assertIn(str(status), backend._deepseek_error_message(error))

    def test_sop_and_report_use_selected_deepseek_provider(self):
        from langchain_core.documents import Document
        store = Mock()
        store.similarity_search.return_value = [Document(page_content="Demo instructions.", metadata={"source": "demo.pdf"})]
        with patch.object(backend, "SOP_MAX_L2_DISTANCE", 1e9), patch.object(backend, "_get_deepseek_chain") as chain_factory:
            chain_factory.return_value.invoke.return_value = "Use the documented procedure."
            answer, sources = backend.answer_sop(store, "What procedure is documented?")
            self.assertEqual(answer, "Use the documented procedure.")
            self.assertIn("demo.pdf", sources)
            frame = pd.DataFrame({
                "issue_id": ["A"], "reported_at": pd.to_datetime(["2026-08-02"]),
                "region": ["North"], "team": ["IT"], "issue_category": ["Access"],
                "priority": ["High"], "status": ["Resolved"],
                "resolution_time_hours": [1.0], "issue_description": ["Fictional test"],
            })
            report = backend.make_html_report(frame)
        self.assertIn("Executive Summary", report)
        self.assertIn("Use the documented procedure.", report)
        self.assertEqual(chain_factory.return_value.invoke.call_count, 2)
