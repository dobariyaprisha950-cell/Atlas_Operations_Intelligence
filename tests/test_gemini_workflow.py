"""Offline integration tests; no Gemini or n8n network calls are made here."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import backend


def sample_frame():
    return pd.DataFrame({
        "issue_id": ["A", "B"],
        "reported_at": pd.to_datetime(["2025-01-02", "2025-02-03"]),
        "region": ["North", "South"], "team": ["IT", "Ops"],
        "issue_category": ["Access", "Network"], "priority": ["High", "Low"],
        "status": ["Resolved", "Open"], "resolution_time_hours": [4.0, None],
        "issue_description": ["Example one", "Example two"],
    })


class TinyEmbeddings(Embeddings):
    """Deterministic local embeddings for exercising FAISS without downloads."""
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0, 0.5] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


class GeminiWorkflowTests(unittest.TestCase):
    def tearDown(self):
        backend.get_gemini_client.cache_clear()

    def test_client_configuration_and_reuse(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-preferred-test-key", "GOOGLE_API_KEY": "legacy-test-key"}):
            with patch("langchain_google_genai.ChatGoogleGenerativeAI") as constructor:
                first = backend.get_gemini_client()
                second = backend.get_gemini_client()
                self.assertIs(first, second)
                self.assertEqual(constructor.call_count, 1)
                self.assertEqual(constructor.call_args.kwargs["api_key"], "gemini-preferred-test-key")
                self.assertEqual(constructor.call_args.kwargs["model"], backend.GEMINI_MODEL_ID)
                self.assertEqual(constructor.call_args.kwargs["retries"], 2)
                self.assertEqual(constructor.call_args.kwargs["request_timeout"], 20)
                self.assertEqual(constructor.call_args.kwargs["api_transport"], "rest")

    def test_google_key_is_legacy_fallback(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "legacy-test-key"}):
            self.assertEqual(backend.get_gemini_api_key(), "legacy-test-key")

    def test_connectivity_probe_uses_shared_client(self):
        fake_client = Mock()
        fake_client.invoke.return_value = Mock(content="Atlas Gemini connection OK")
        backend.get_gemini_client.cache_clear()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}):
            with patch("backend.get_gemini_client", return_value=fake_client):
                ok, message = backend.test_gemini_connectivity()
        self.assertTrue(ok)
        self.assertIn("responded successfully", message)
        fake_client.invoke.assert_called_once()

    def test_chat_invokes_shared_gemini_with_pandas_facts(self):
        frame = sample_frame()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}):
            with patch("backend._invoke_gemini", return_value="Two issues; one is unresolved.") as invoke:
                result = backend.answer_operations_question(frame, "Summarize issue counts")
        self.assertIn("Two issues", result)
        self.assertIn("PANDAS FACTS", invoke.call_args.args[1])

    def test_sop_retrieval_context_is_sent_to_gemini(self):
        from langchain_community.vectorstores import FAISS
        store = FAISS.from_documents(
            [Document(page_content="Demo procedure says record an issue ID.", metadata={"source": "guide.pdf"})],
            TinyEmbeddings(),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}):
            with patch("backend.SOP_MAX_L2_DISTANCE", 1e9):
                with patch("backend._invoke_gemini", return_value="Record the issue ID.") as invoke:
                    answer, sources = backend.answer_sop(store, "What procedure is documented?")
        self.assertEqual(answer, "Record the issue ID.")
        self.assertIn("guide.pdf", sources)
        self.assertIn("Demo procedure", invoke.call_args.args[0])

    def test_deadline_and_auth_errors_are_distinguished(self):
        timeout_error = type("DeadlineExceeded", (Exception,), {"code": 504})()
        auth_error = type("Forbidden", (Exception,), {"code": 403})()
        self.assertIn("HTTP 504", backend._gemini_error_message(timeout_error))
        self.assertIn("HTTP 403", backend._gemini_error_message(auth_error))

    def test_missing_gemini_module_error_identifies_module_without_secret(self):
        error = ModuleNotFoundError("No module named 'sample_missing_sdk'", name="sample_missing_sdk")
        message = backend._gemini_error_message(error)
        self.assertIn("sample_missing_sdk", message)
        self.assertIn("active environment", message)

    def test_gemini_connection_error_is_not_reported_as_authentication_failure(self):
        error = __import__("requests").ConnectionError("network blocked")
        message = backend._gemini_error_message(error)
        self.assertIn("outbound HTTPS", message)
        self.assertIn("does not indicate an invalid API key", message)

    def test_report_calls_gemini_and_embeds_narrative(self):
        with patch("backend._invoke_gemini", return_value="The North region has the largest recorded load.") as invoke:
            html = backend.make_html_report(sample_frame())
        self.assertIn("Executive Summary", html)
        self.assertIn("North region has the largest recorded load", html)
        self.assertIn("AUTHORITATIVE PANDAS FACTS", invoke.call_args.args[1])

    def test_report_html_offline(self):
        html = backend.make_html_report(sample_frame(), use_gemini=False)
        self.assertIn("Atlas Operations Performance Report", html)
        self.assertIn("Team Performance", html)

    def test_email_report_has_dynamic_kpis_and_email_safe_layout(self):
        html = backend.make_html_report(sample_frame(), use_gemini=False)
        facts = backend.analyze(sample_frame())
        self.assertIn(f">{facts['total']}</div>", html)
        self.assertIn(f">{facts['unresolved']}</div>", html)
        self.assertIn(f"{facts['average']:.2f} hours</div>", html)
        self.assertIn("KPI Summary", html)
        self.assertIn("role=\"presentation\"", html)
        self.assertIn("style=\"font:", html)
        self.assertIn("@media only screen and (max-width:600px)", html)
        self.assertNotIn("display:flex", html)
        self.assertNotIn("display:grid", html)
        self.assertIn("@media print", html)
        for section in (
            "Executive Summary", "KPI Summary", "Category Analysis", "Team Performance",
            "Key Findings", "Recommended Follow-up Actions", "Data Quality Notes",
        ):
            self.assertIn(section, html)
        for removed in ("Issue Status", "Status-wise Analysis", "Regional Distribution", "Region-wise",
                        "Monthly Issue Trend", "Monthly Trends", "Monthly issue volume"):
            self.assertNotIn(removed, html)

    def test_every_report_text_color_declaration_is_pure_white(self):
        from html.parser import HTMLParser
        import re

        class StyleCollector(HTMLParser):
            def __init__(self):
                super().__init__()
                self.styles = []
                self.in_style = False
            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if attrs.get("style"):
                    self.styles.append(attrs["style"])
                if tag == "style":
                    self.in_style = True
            def handle_endtag(self, tag):
                if tag == "style":
                    self.in_style = False
            def handle_data(self, data):
                if self.in_style:
                    self.styles.append(data)

        html = backend.make_html_report(sample_frame(), use_gemini=False)
        parser = StyleCollector()
        parser.feed(html)
        color_values = [value.strip().upper().replace("!IMPORTANT", "").strip()
                        for style in parser.styles
                        for value in re.findall(r"(?:^|[;{])\s*color\s*:\s*([^;}]+)", style, re.IGNORECASE)]
        self.assertTrue(color_values)
        self.assertTrue(all(value == "#FFFFFF" for value in color_values), color_values)
        self.assertIn("-webkit-text-fill-color:#FFFFFF!important", html)
        self.assertIn("a:visited", html)

    def test_report_backgrounds_match_dark_app_theme_inline(self):
        html = backend.make_html_report(sample_frame(), use_gemini=False)
        for color in ("#0b1020", "#11182a", "#151e33", "#1b2540", "#29344d"):
            self.assertIn(color, html)
        self.assertIn('class="email-shell" width="700"', html)
        self.assertIn("background:#11182a;border:1px solid #29344d", html)
        self.assertIn("background:#151e33", html)
        self.assertIn("background:#1b2540;color:#FFFFFF", html)

    def test_report_html_tags_are_balanced_and_categories_are_dynamic(self):
        from html.parser import HTMLParser

        class BalanceParser(HTMLParser):
            void = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
            def __init__(self):
                super().__init__()
                self.stack, self.errors = [], []
            def handle_starttag(self, tag, attrs):
                if tag not in self.void:
                    self.stack.append(tag)
            def handle_endtag(self, tag):
                if not self.stack or self.stack[-1] != tag:
                    self.errors.append(tag)
                else:
                    self.stack.pop()

        html = backend.make_html_report(sample_frame(), use_gemini=False)
        parser = BalanceParser()
        parser.feed(html)
        parser.close()
        self.assertEqual(parser.errors, [])
        self.assertEqual(parser.stack, [])
        self.assertIn("Network", html)
        self.assertIn("Access", html)
        self.assertIn("Operations", html)
        self.assertIn("IT", html)

    def test_preview_and_email_callbacks_share_report_generator(self):
        import app
        expected_html = "<html><body><h1>Same generated report</h1></body></html>"
        frame = sample_frame()
        with patch("app.make_html_report", return_value=expected_html) as generator:
            preview, state = app.create_report(frame)
            generator.assert_called_once_with(frame)
            generator.reset_mock()
            with patch("app.has_recent_report_submission", return_value=False), \
                 patch("app.send_report", return_value="Sent"):
                email_preview, _, status = app.send_latest_report(frame, "manager@example.com", None)
        self.assertEqual(preview, expected_html)
        self.assertEqual(state, expected_html)
        self.assertEqual(email_preview, expected_html)
        self.assertEqual(status, "Sent")
        generator.assert_called_once_with(frame)


class N8nWorkflowTests(unittest.TestCase):
    def setUp(self):
        # Keep the developer's real project .env out of mocked webhook tests.
        self._env_path_patch = patch.object(backend, "PROJECT_ENV_PATH", Path(__file__).with_name("_missing_test_env"))
        self._env_path_patch.start()

    def tearDown(self):
        backend._RECENT_SUBMISSIONS.clear()
        self._env_path_patch.stop()

    def test_mocked_payload_success_and_dedup(self):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"success": True}
        response.raise_for_status.return_value = None
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.invalid/webhook/test"}):
            with patch("backend.requests.post", return_value=response) as post:
                first = backend.send_report("manager@example.com", "<html><h1>Atlas</h1></html>")
                duplicate = backend.send_report("manager@example.com", "<html><h1>Atlas</h1></html>")
        self.assertIn("not confirmed", first)
        self.assertIn("duplicate", duplicate)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(set(payload), {"recipient", "report_title", "html_report"})
        self.assertEqual(post.call_count, 1)

    def test_mocked_timeout_and_http_failure(self):
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.invalid/webhook/test"}):
            with patch("backend.requests.post", side_effect=__import__("requests").Timeout):
                self.assertIn("timed out", backend.send_report("manager@example.com", "<h1>Atlas</h1>"))
            err_response = Mock(status_code=502)
            http_error = __import__("requests").HTTPError(response=err_response)
            with patch("backend.requests.post", side_effect=http_error):
                self.assertIn("HTTP error", backend.send_report("manager@example.com", "<h1>Atlas</h1>"))

    def test_test_webhook_url_is_rejected_with_guidance(self):
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "http://localhost:5678/webhook-test/report"}):
            message = backend.send_report("manager@example.com", "<h1>Atlas</h1>")
        self.assertIn("test webhook", message)

    def test_project_production_url_wins_over_stale_process_test_url(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text("N8N_WEBHOOK_URL=http://localhost:5678/webhook/atlas-report\n", encoding="utf-8")
            with patch.object(backend, "PROJECT_ENV_PATH", env_path), \
                 patch.dict(os.environ, {"N8N_WEBHOOK_URL": "http://localhost:5678/webhook-test/atlas-report"}), \
                 patch("backend.requests.post", return_value=Mock(ok=True, status_code=200)) as post:
                post.return_value.json.return_value = {"success": True, "email_delivered": True}
                result = backend.send_report("manager@example.com", "<html><h1>Atlas</h1></html>")
        self.assertIn("confirmed", result)
        self.assertEqual(post.call_args.args[0], "http://localhost:5678/webhook/atlas-report")

    def test_project_test_webhook_url_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text("N8N_WEBHOOK_URL=http://localhost:5678/webhook-test/atlas-report\n", encoding="utf-8")
            with patch.object(backend, "PROJECT_ENV_PATH", env_path), \
                 patch.dict(os.environ, {"N8N_WEBHOOK_URL": "http://localhost:5678/webhook/atlas-report"}), \
                 patch("backend.requests.post") as post:
                message = backend.send_report("manager@example.com", "<html><h1>Atlas</h1></html>")
        self.assertIn("test webhook", message)
        post.assert_not_called()

    def test_payload_uses_each_dashboard_recipient_and_rejects_invalid_values(self):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"success": True, "email_delivered": True}
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.invalid/webhook/report"}), \
             patch("backend.requests.post", return_value=response) as post:
            for recipient in ("client.one@example.com", "client.two@example.com"):
                backend._RECENT_SUBMISSIONS.clear()
                result = backend.send_report(recipient, "<html><h1>Atlas</h1></html>")
                self.assertIn("confirmed", result)
                self.assertEqual(post.call_args.kwargs["json"]["recipient"], recipient)
            calls_before_invalid = post.call_count
            invalid_result = backend.send_report("invalid-address", "<html><h1>Atlas</h1></html>")
        self.assertIn("Invalid recipient", invalid_result)
        self.assertEqual(post.call_count, calls_before_invalid)

    def test_outbound_webhook_request_is_post_json_with_complete_payload(self):
        import json
        import requests
        recipient = "employee@example.com"
        report = "<html><body><h1>Generated operations report</h1></body></html>"
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"success": True, "email_delivered": True}
        captured = {}

        def capture_post(url, **kwargs):
            request = requests.Request("POST", url, json=kwargs["json"]).prepare()
            captured.update(method=request.method, url=request.url, headers=request.headers, body=request.body)
            return response

        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.invalid/webhook/atlas-report"}), \
             patch("backend.requests.post", side_effect=capture_post) as post, \
             self.assertLogs("backend", level="INFO") as request_logs:
            result = backend.send_report(recipient, report)

        self.assertIn("confirmed", result)
        self.assertEqual(post.call_args.kwargs["timeout"], 20)
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["url"], "https://n8n.invalid/webhook/atlas-report")
        self.assertEqual(captured["headers"]["Content-Type"], "application/json")
        decoded = json.loads(captured["body"])
        self.assertEqual(decoded, {
            "recipient": recipient,
            "report_title": "Atlas Operations Performance Report",
            "html_report": report,
        })
        logs = "\n".join(request_logs.output)
        self.assertIn("endpoint_kind=production", logs)
        self.assertIn("status=200", logs)
        self.assertIn("email_delivered=True", logs)
        self.assertNotIn(recipient, logs)
        self.assertNotIn(report, logs)
        self.assertNotIn("n8n.invalid", logs)

    def test_production_webhook_404_is_actionable(self):
        response = Mock(ok=False, status_code=404)
        response.json.return_value = {"message": "not registered"}
        backend._RECENT_SUBMISSIONS.clear()
        with patch.dict(os.environ, {"N8N_WEBHOOK_URL": "https://n8n.invalid/webhook/report"}):
            with patch("backend.requests.post", return_value=response):
                result = backend.send_report("manager@example.com", "<html><h1>Atlas</h1></html>")
        self.assertIn("HTTP 404", result)
        self.assertIn("workflow is active", result)


class SingleClickEmailTests(unittest.TestCase):
    def test_send_button_generates_current_report_then_submits(self):
        import app
        with patch("app.has_recent_report_submission", return_value=False), \
             patch("app.make_html_report", return_value="<html><h1>Latest</h1></html>") as generate, \
             patch("app.send_report", return_value="Email delivery confirmed by n8n.") as submit:
            html, state, status = app.send_latest_report(sample_frame(), "manager@example.com", None)
        self.assertEqual(html, "<html><h1>Latest</h1></html>")
        self.assertEqual(state, html)
        self.assertEqual(status, "Email delivery confirmed by n8n.")
        generate.assert_called_once()
        submit.assert_called_once()
        self.assertEqual(submit.call_args.args[0], "manager@example.com")
        self.assertEqual(submit.call_args.args[1], html)
        self.assertIn("idempotency_key", submit.call_args.kwargs)

    def test_dashboard_recipient_flows_unchanged_into_webhook_helper(self):
        import app
        for address in ("employee.one@example.com", "employee.two@example.com"):
            with patch("app.has_recent_report_submission", return_value=False), \
                 patch("app.make_html_report", return_value="<html><h1>Report</h1></html>"), \
                 patch("app.send_report", return_value="Email delivery confirmed by n8n.") as submit:
                _, _, status = app.send_latest_report(sample_frame(), address, None)
            self.assertIn("confirmed", status)
            self.assertEqual(submit.call_args.args[0], address)


if __name__ == "__main__":
    unittest.main()
