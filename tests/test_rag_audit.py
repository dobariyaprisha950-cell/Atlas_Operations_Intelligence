"""Offline regressions for assistant routing and connectivity responses."""
import unittest
from unittest.mock import Mock, patch

import app
import backend


class AssistantAuditTests(unittest.TestCase):
    def test_probe_rejects_empty_and_unsupported_content(self):
        for content in (None, "", "  ", [], {"text": "unexpected"}):
            with self.subTest(content=content):
                client = Mock()
                client.invoke.return_value = Mock(content=content)
                with patch.object(backend, "_GEMINI_PROBE_LAST_RESULT", None), \
                     patch.object(backend, "get_gemini_api_key", return_value="test-key"), \
                     patch.object(backend, "get_gemini_client", return_value=client):
                    ok, message = backend.test_gemini_connectivity()
                self.assertFalse(ok)
                self.assertIn("empty or unsupported", message)

    def test_empty_and_missing_sop_questions(self):
        self.assertEqual(app.ask_atlas(None, None, "  ")[0], "Enter a question to continue.")
        answer, sources = app.ask_atlas(None, None, "What is the escalation procedure?")
        self.assertIn("Upload an Operations SOP", answer)
        self.assertEqual(sources, "")

    def test_explicit_sop_question_uses_retrieval_callback(self):
        store = object()
        with patch.object(app, "answer_sop", return_value=("answer", "source")) as retrieve:
            self.assertEqual(app.ask_atlas(None, store, "What is the SOP procedure?"), ("answer", "source"))
        retrieve.assert_called_once_with(store, "What is the SOP procedure?")

    def test_analytics_question_uses_dataset_callback(self):
        frame = object()
        with patch.object(app, "answer_operations_question", return_value="answer") as analyze:
            answer, source = app.ask_atlas(frame, None, "How many issues are open?")
        analyze.assert_called_once_with(frame, "How many issues are open?")
        self.assertEqual(answer, "answer")
        self.assertIn("Pandas", source)

    def test_callback_failure_is_reported(self):
        with patch.object(app, "answer_operations_question", side_effect=RuntimeError("private detail")):
            answer, source = app.ask_atlas(None, None, "Summarize issues")
        self.assertIn("could not complete", answer)
        self.assertNotIn("private detail", answer)
        self.assertEqual(source, "")

    def test_sop_callback_reports_gemini_deadline(self):
        from langchain_core.documents import Document

        store = Mock()
        store.similarity_search.return_value = [Document(page_content="Record the issue ID.")]
        deadline = type("DeadlineExceeded", (Exception,), {"code": 504})()
        with patch.object(backend, "get_gemini_api_key", return_value="test-key"), \
             patch.object(backend, "_invoke_gemini", side_effect=deadline):
            answer, sources = app.ask_atlas(None, store, "What is the SOP procedure?")
        self.assertIn("HTTP 504", answer)
        self.assertIn("Record the issue ID", sources)

    def test_sop_without_retrieved_documents_does_not_call_gemini(self):
        store = Mock()
        store.similarity_search.return_value = []
        with patch.object(backend, "get_gemini_api_key", return_value="test-key"), \
             patch.object(backend, "_invoke_gemini") as invoke:
            answer, sources = app.ask_atlas(None, store, "What is the SOP procedure?")
        self.assertEqual(answer, backend.MISSING_SOP)
        self.assertEqual(sources, "")
        invoke.assert_not_called()
