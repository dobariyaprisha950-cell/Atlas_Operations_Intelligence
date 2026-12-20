"""Offline data, file, analytics, and report regression tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from langchain_core.embeddings import Embeddings

import backend


class TestEmbeddings(Embeddings):
    """Deterministic local embedding substitute; no model download/network."""

    def embed_documents(self, texts):
        return [[float(len(text)), 1.0, 0.5] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


class DataProcessingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        # Small deterministic fixture keeps edge-case tests independent of the
        # larger, rubric-aligned fictional sample dataset.
        self.source = pd.DataFrame({
            "issue_id": ["DEMO-1001", "DEMO-1002", "DEMO-1003", "DEMO-1004", "DEMO-1005"],
            "reported_at": ["2025-01-04", "2025-01-12", "2025-02-02", "2025-02-11", "2025-03-03"],
            "region": ["North", "South", "West", "East", "North"],
            "team": ["IT Support", "Network Operations", "IT Support", "Facilities", "Network Operations"],
            "issue_category": ["Access & Login", "Connectivity", "Access & Login", "Hardware", "Connectivity"],
            "priority": ["High", "Medium", "Critical", "Low", "High"],
            "status": ["Resolved", "Open", "Closed", "In Progress", "Resolved"],
            "resolution_time_hours": [3.5, None, 7.0, None, 5.0],
            "issue_description": ["Demonstration record only"] * 5,
        })
        self.csv_path = self.root / "issues.csv"

    def tearDown(self):
        self.temp_dir.cleanup()

    def load_frame(self, frame: pd.DataFrame):
        frame.to_csv(self.csv_path, index=False)
        return backend.load_issues(str(self.csv_path))

    def test_sample_metrics_are_computed_from_loaded_rows(self):
        frame, summary = backend.load_issues(
            str(Path(__file__).parents[1] / "sample_data" / "operations_issues.csv")
        )
        metrics = backend.analyze(frame)
        self.assertEqual((summary["total_records"], summary["valid_records"], summary["invalid_records"]), (84, 84, 0))
        self.assertEqual(metrics["total"], 84)
        self.assertEqual((metrics["open"], metrics["in_progress"], metrics["resolved"], metrics["closed"]), (5, 7, 60, 12))
        self.assertEqual(metrics["unresolved"], 12)
        self.assertAlmostEqual(metrics["average"], 22.23)
        self.assertEqual(metrics["categories"], ["Access & Login"])
        self.assertEqual(metrics["teams"], ["IT Support"])
        self.assertEqual(metrics["monthly"].to_dict(), {"2026-08": 25, "2026-09": 30, "2026-10": 29})
        self.assertEqual(metrics["regions"].to_dict(), {"East": 19, "North": 28, "South": 18, "West": 19})

    def test_dashboard_upload_callback_returns_valid_row_preview(self):
        import app
        project_csv = str(Path(__file__).parents[1] / "sample_data" / "operations_issues.csv")
        frame, message, summary, preview = app.load_data(project_csv)
        self.assertEqual(summary["valid_records"], 84)
        self.assertIn("Loaded 84 valid of 84 records", message)
        self.assertEqual(len(preview), 10)
        self.assertEqual(list(preview.columns), list(frame.columns))

    def test_blank_optional_resolution_times_remain_valid(self):
        frame, summary = self.load_frame(self.source)
        self.assertEqual(summary["valid_records"], 5)
        self.assertEqual(summary["invalid_resolution_values"], 0)
        self.assertEqual(frame["resolution_time_hours"].isna().sum(), 2)

    def test_whitespace_only_required_text_is_rejected_and_counted_missing(self):
        cases = {
            "issue_id": " \t\n ", "region": "   ", "team": "\t\t",
            "issue_category": "\n", "priority": "  ", "status": "\t",
            "issue_description": " \n ",
        }
        results = []
        for column, value in cases.items():
            changed = self.source.copy()
            changed.loc[0, column] = value
            _, summary = self.load_frame(changed)
            results.append(summary["valid_records"] == 4 and summary["missing_required_values"] == 1)
        self.assertTrue(all(results), results)

    def test_duplicate_ids_exclude_all_duplicate_rows(self):
        changed = self.source.copy()
        changed.loc[1, "issue_id"] = changed.loc[0, "issue_id"]
        frame, summary = self.load_frame(changed)
        self.assertEqual(summary["duplicate_issue_records"], 2)
        self.assertEqual(summary["valid_records"], 3)
        self.assertNotIn(changed.loc[0, "issue_id"], frame["issue_id"].tolist())

    def test_invalid_status_priority_date_and_resolution_are_rejected(self):
        for column, value, summary_key in (
            ("status", "Unknown", "invalid_statuses"),
            ("priority", "Urgent", "invalid_priorities"),
            ("reported_at", "not-a-date", "invalid_dates"),
            ("resolution_time_hours", -1, "invalid_resolution_values"),
            ("resolution_time_hours", "not-a-number", "invalid_resolution_values"),
            ("resolution_time_hours", float("inf"), "invalid_resolution_values"),
        ):
            changed = self.source.copy()
            if column == "resolution_time_hours" and isinstance(value, str):
                changed[column] = changed[column].astype(object)
            changed.loc[0, column] = value
            _, summary = self.load_frame(changed)
            self.assertEqual(summary[summary_key], 1, (column, value, summary))
            self.assertEqual(summary["valid_records"], 4)

    def test_empty_missing_column_corrupt_csv_and_wrong_extension_fail_clearly(self):
        frame, summary = backend.load_issues(None)
        self.assertIsNone(frame)
        self.assertIn("Upload", summary["error"])

        self.csv_path.write_text("", encoding="utf-8")
        frame, summary = backend.load_issues(str(self.csv_path))
        self.assertIsNone(frame)
        self.assertIn("empty", summary["error"].lower())

        self.csv_path.write_text("issue_id,reported_at\n1,2025-01-01\n", encoding="utf-8")
        frame, summary = backend.load_issues(str(self.csv_path))
        self.assertIsNone(frame)
        self.assertIn("Missing required columns", summary["error"])

        self.csv_path.write_text('a,b\n"unterminated,1', encoding="utf-8")
        frame, summary = backend.load_issues(str(self.csv_path))
        self.assertIsNone(frame)
        self.assertIn("malformed", summary["error"].lower())

        wrong = self.root / "issues.json"
        wrong.write_text("{}", encoding="utf-8")
        frame, summary = backend.load_issues(str(wrong))
        self.assertIsNone(frame)
        self.assertIn("Supported", summary["error"])

    def test_header_only_dataset_is_empty_but_does_not_crash(self):
        empty = self.source.iloc[0:0].copy()
        frame, summary = self.load_frame(empty)
        self.assertEqual(summary["total_records"], 0)
        self.assertEqual(summary["valid_records"], 0)
        self.assertEqual(summary["invalid_records"], 0)
        self.assertTrue(frame.empty)
        self.assertIsNone(backend.analyze(frame))

    def test_xlsx_upload_and_corrupt_excel_are_handled(self):
        xlsx = self.root / "issues.xlsx"
        self.source.to_excel(xlsx, index=False)
        frame, summary = backend.load_issues(str(xlsx))
        self.assertEqual(summary["valid_records"], 5)
        self.assertEqual(len(frame), 5)

        for extension in ("xlsx", "xls"):
            corrupt = self.root / f"corrupt.{extension}"
            corrupt.write_bytes(b"not an Excel workbook")
            frame, summary = backend.load_issues(str(corrupt))
            self.assertIsNone(frame)
            self.assertIn("Could not read", summary["error"])

    def test_sop_pdf_and_txt_extraction_and_corruption(self):
        project = Path(__file__).parents[1]
        pdf_text = backend.read_sop(str(project / "sample_data" / "operations_sop.pdf"))
        self.assertGreater(len(pdf_text.strip()), 100)

        txt = self.root / "guide.txt"
        txt.write_text("Documented procedure: record the issue ID.", encoding="utf-8")
        self.assertIn("record the issue ID", backend.read_sop(str(txt)))

        corrupt_pdf = self.root / "broken.pdf"
        corrupt_pdf.write_bytes(b"not a PDF")
        with self.assertRaises(Exception):
            backend.read_sop(str(corrupt_pdf))

        invalid_txt = self.root / "invalid.txt"
        invalid_txt.write_bytes(b"\xff\xfe\xff")
        with self.assertRaises(UnicodeDecodeError):
            backend.read_sop(str(invalid_txt))

        import app
        with patch("app.build_sop_index", side_effect=UnicodeDecodeError("utf-8", b"x", 0, 1, "invalid")):
            store, message = app.process_sop(str(invalid_txt))
        self.assertIsNone(store)
        self.assertIn("SOP processing failed", message)

        empty_txt = self.root / "empty.txt"
        empty_txt.write_text(" \n\t ", encoding="utf-8")
        with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=TestEmbeddings()):
            with self.assertRaisesRegex(ValueError, "No readable text"):
                backend.build_sop_index(str(empty_txt))

    def test_txt_indexing_builds_chunks_and_faiss_retrieval(self):
        txt = self.root / "long_guide.txt"
        text = " ".join(f"Procedure section {i}: document the issue ID and escalate by priority." for i in range(80))
        txt.write_text(text, encoding="utf-8")
        with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=TestEmbeddings()):
            store = backend.build_sop_index(str(txt))
            alternate = self.root / "alternate.txt"
            alternate.write_text("Alternate safety procedure for review.", encoding="utf-8")
            refreshed_store = backend.build_sop_index(str(alternate))
        self.assertGreater(store.index.ntotal, 1)
        docs = store.similarity_search("document the issue ID", k=4)
        self.assertTrue(docs)
        self.assertTrue(all(doc.metadata["source"] == "long_guide.txt" for doc in docs))
        self.assertEqual(refreshed_store.similarity_search("safety procedure", k=1)[0].metadata["source"], "alternate.txt")

    def test_sop_empty_and_failed_retrieval_use_safe_fallbacks(self):
        class EmptyStore:
            def similarity_search(self, question, k):
                return []

        class BrokenStore:
            def similarity_search(self, question, k):
                raise RuntimeError("private backend detail")

        with patch("backend.get_gemini_api_key", return_value="non-empty-test-key"):
            missing, sources = backend.answer_sop(EmptyStore(), "What is the official escalation phone number?")
            failed, failure_sources = backend.answer_sop(BrokenStore(), "How do I escalate?")
        self.assertEqual(missing, backend.MISSING_SOP)
        self.assertEqual(sources, "")
        self.assertIn("SOP retrieval failed", failed)
        self.assertNotIn("private backend detail", failed)
        self.assertEqual(failure_sources, "")

    def test_offline_report_contains_dataset_values_and_empty_data_errors(self):
        frame, _ = backend.load_issues(
            str(Path(__file__).parents[1] / "sample_data" / "operations_issues.csv")
        )
        report = backend.make_html_report(frame, use_gemini=False)
        for expected in ("Atlas Operations Performance Report", "84", "Executive Summary", "KPI Summary",
                         "Category Analysis", "Team Performance", "Key Findings",
                         "Recommended Follow-up Actions", "Data Quality Notes"):
            self.assertIn(expected, report)
        for removed in ("Issue Status", "Status-wise Analysis", "Regional Distribution", "Region-wise",
                        "Monthly Issue Trend", "Monthly Trends"):
            self.assertNotIn(removed, report)
        with self.assertRaises(ValueError):
            backend.make_html_report(None, use_gemini=False)
        with self.assertRaises(ValueError):
            backend.make_html_report(pd.DataFrame(), use_gemini=False)


if __name__ == "__main__":
    unittest.main()
