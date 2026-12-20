"""Checks that the small RAG gold set refers to the actual demo SOP."""
import json
import re
import unittest
from pathlib import Path

import backend


class RagEvaluationDatasetTests(unittest.TestCase):
    def test_dataset_covers_required_question_classes(self):
        path = Path(__file__).parent / "data" / "rag_evaluation_dataset.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        kinds = {case["type"] for case in cases}
        self.assertEqual(len(cases), 12)
        self.assertTrue({"direct_factual", "procedural", "multi_section", "unavailable_detail_documented",
                         "ambiguous", "unrelated"}.issubset(kinds))
        self.assertTrue(all(case.get("expected_answer_contains") for case in cases))

    def test_all_gold_section_labels_exist_in_actual_pdf(self):
        path = Path(__file__).parents[1] / "sample_data" / "operations_sop.pdf"
        text = backend.read_sop(str(path))
        actual = set(re.findall(r"(?m)^\s*(\d+)\.\s+[^\n]+", text))
        cases = json.loads((Path(__file__).parent / "data" / "rag_evaluation_dataset.json").read_text(encoding="utf-8"))
        expected = {section for case in cases for section in case["expected_sections"]}
        self.assertEqual(expected, actual)
