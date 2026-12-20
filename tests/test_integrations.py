"""Backend integration contract tests; all external calls are mocked."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

import backend


def _valid_df():
    return pd.DataFrame({
        "issue_id": ["1", "2"],
        "reported_at": pd.to_datetime(["2025-01-01", "2025-02-01"]),
        "region": ["North", "South"], "team": ["IT", "Ops"],
        "issue_category": ["Access", "Network"], "priority": ["High", "Low"],
        "status": ["Resolved", "Open"], "resolution_time_hours": [4.0, None],
        "issue_description": ["Sample issue A", "Sample issue B"],
    })


class IntegrationContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        missing_env = Path(self.temp_dir.name) / "no-project-env"
        self.env_path_patch = patch.object(backend, "PROJECT_ENV_PATH", missing_env)
        self.env_path_patch.start()
        backend._RECENT_SUBMISSIONS.clear()

    def tearDown(self):
        backend._RECENT_SUBMISSIONS.clear()
        self.env_path_patch.stop()
        self.temp_dir.cleanup()

    def test_gemini_config_missing_is_clear(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            result = backend.answer_operations_question(_valid_df(), "Summarize issues")
        self.assertIn("Configure GEMINI_API_KEY", result)

    def test_report_contains_computed_findings(self):
        html = backend.make_html_report(_valid_df(), use_gemini=False)
        self.assertIn("Atlas Operations Performance Report", html)
        self.assertIn("2", html)
        self.assertIn("Recommended Follow-up Actions", html)
        self.assertIn("KPI Summary", html)

    def test_report_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            backend.make_html_report(None)

    def test_n8n_missing_config_and_input_validation(self):
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": ""}):
            self.assertIn("Invalid recipient", backend.send_report("bad", "<h1>Report</h1>"))
            self.assertIn("Generate a report", backend.send_report("user@example.com", ""))
            self.assertIn("Configure N8N_WEBHOOK_URL", backend.send_report("user@example.com", "<h1>Report</h1>"))

    def test_n8n_payload_and_submitted_response(self):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"success": True}
        response.raise_for_status.return_value = None
        captured = {}

        def post(url, **kwargs):
            captured["url"] = url
            captured.update(kwargs)
            return response

        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.example/webhook/test"}), \
             patch("backend.requests.post", side_effect=post):
            msg = backend.send_report("user@example.com", "<html><h1>Report</h1></html>")
        self.assertIn("submitted", msg)
        self.assertIn("not confirmed", msg)
        self.assertEqual(captured["json"]["recipient"], "user@example.com")
        self.assertEqual(captured["json"]["report_title"], "Atlas Operations Performance Report")
        self.assertIn("html_report", captured["json"])
        self.assertGreater(captured["timeout"], 0)

    def test_n8n_duplicate_submission_is_suppressed(self):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"success": True}
        calls = []
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.example/webhook/test"}), \
             patch("backend.requests.post", side_effect=lambda *args, **kwargs: (calls.append(1) or response)):
            report = "<html><h1>Report</h1></html>"
            backend.send_report("user@example.com", report)
            result = backend.send_report("user@example.com", report)
        self.assertEqual(len(calls), 1)
        self.assertIn("duplicate", result)

    def test_n8n_connection_failure_is_reported(self):
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.example/webhook/test"}), \
             patch("backend.requests.post", side_effect=requests.ConnectionError("no network")):
            result = backend.send_report("user@example.com", "<h1>Report</h1>")
        self.assertIn("connection failed", result)


if __name__ == "__main__":
    unittest.main()
