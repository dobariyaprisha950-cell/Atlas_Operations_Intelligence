"""Offline tests for SOP persistence and question routing."""
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import app
import backend


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float("escalat" in text.lower()), float("assign" in text.lower()), 1.0]


class SopPersistenceTests(unittest.TestCase):
    def test_round_trip_preserves_vectors_text_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "indexes"
            source = Path(tmp) / "guide.txt"
            source.write_text("Escalation guidance. Assignment guidance.", encoding="utf-8")
            documents = [Document(page_content="Escalation guidance.", metadata={
                             "source": "guide.txt", "section": "1. Escalation", "page": None, "chunk": 0}),
                         Document(page_content="Assignment guidance.", metadata={
                             "source": "guide.txt", "section": "2. Assignment", "page": None, "chunk": 1})]
            original = FAISS.from_documents(documents, TestEmbeddings())
            self.assertIsNone(backend.load_saved_sop_index(root))
            backend.save_sop_index(str(source), original, root)
            source.unlink()
            with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=TestEmbeddings()):
                restored = backend.load_saved_sop_index(root)
            self.assertEqual(restored.index.ntotal, 2)
            result = restored.similarity_search("escalation", k=1)[0]
            self.assertEqual(result.page_content, "Escalation guidance.")
            self.assertEqual(result.metadata, {
                "source": "guide.txt", "section": "1. Escalation", "page": None, "chunk": 0,
            })

    def test_invalid_saved_manifest_is_reported_by_restore_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "current.json").write_text('{"index":"invalid"}', encoding="utf-8")
            with patch.object(backend, "SOP_INDEX_DIRECTORY", root):
                store, message = app.restore_sop()
            self.assertIsNone(store)
            self.assertIn("could not be restored", message)

    def test_previous_persistence_format_is_rebuilt_from_saved_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "indexes"
            source = Path(tmp) / "guide.txt"
            source.write_text("Escalation guidance.", encoding="utf-8")
            store = FAISS.from_documents(
                [Document(page_content="Escalation guidance.", metadata={"source": "guide.txt"})],
                TestEmbeddings(),
            )
            backend.save_sop_index(str(source), store, root)
            pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
            old_folder = root / pointer["index"]
            manifest_path = old_folder / "documents.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["version"] = 2
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(backend, "build_sop_index", return_value=store) as rebuild:
                restored = backend.load_saved_sop_index(root)
            rebuild.assert_called_once()
            self.assertIs(restored, store)
            current = json.loads((root / "current.json").read_text(encoding="utf-8"))
            migrated = json.loads((root / current["index"] / "documents.json").read_text(encoding="utf-8"))
            self.assertEqual(migrated["version"], 4)

    def test_support_procedure_routes_to_sop(self):
        store = object()
        with patch.object(app, "answer_sop", return_value=("answer", "source")) as answer:
            result = app.ask_atlas(None, store, "What should the support team do when an issue remains unresolved?")
        self.assertEqual(result, ("answer", "source"))
        answer.assert_called_once()

    def test_numeric_unresolved_question_routes_to_analytics(self):
        with patch.object(app, "answer_operations_question", return_value="answer") as answer:
            result = app.ask_atlas(object(), object(), "How many issues are unresolved?")
        self.assertEqual(result[0], "answer")
        answer.assert_called_once()

    def test_unrelated_question_does_not_invoke_ai(self):
        with patch.object(app, "answer_operations_question") as analytics, patch.object(app, "answer_sop") as sop:
            result, _ = app.ask_atlas(object(), object(), "What is the weather?")
        self.assertIn("operational issue data", result)
        analytics.assert_not_called()
        sop.assert_not_called()

    def test_low_relevance_sop_match_is_rejected_before_model_call(self):
        class LowRelevanceStore:
            index = type("Index", (), {"ntotal": 1})()

            def similarity_search_with_score(self, query, k):
                return [(Document(page_content="Unrelated section", metadata={"source": "demo.pdf"}), 2.0)]

            def max_marginal_relevance_search(self, *args, **kwargs):
                raise AssertionError("Low relevance should be rejected before MMR selection")

        with patch.object(backend, "get_active_model_key", return_value="configured-test-key"), patch.object(backend, "_invoke_atlas_model") as invoke:
            answer, sources = backend.answer_sop(LowRelevanceStore(), "What is the SOP procedure?")
        self.assertEqual(answer, backend.MISSING_SOP)
        self.assertEqual(sources, "")
        invoke.assert_not_called()

    def test_retrieved_citations_remain_visible_when_model_key_is_missing(self):
        store = type("Store", (), {
            "similarity_search": lambda self, query, k: [Document(
                page_content="Route access issues to IT Support.",
                metadata={"source": "guide.pdf", "section": "2. Team Responsibilities", "page": 1},
            )]
        })()
        with patch.object(backend, "get_active_model_key", return_value=""):
            answer, sources = backend.answer_sop(store, "Which team handles access issues?")
        self.assertIn("Configure", answer)
        self.assertIn("guide.pdf", sources)
        self.assertIn("Team Responsibilities", sources)
        self.assertIn("page 1", sources)
