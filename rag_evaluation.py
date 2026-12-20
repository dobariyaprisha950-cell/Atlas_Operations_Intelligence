"""Reproducible offline retrieval evaluation using the bundled synthetic SOP."""
from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import backend
import app

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "tests" / "data" / "rag_evaluation_dataset.json"
SOP_PATH = ROOT / "sample_data" / "operations_sop.pdf"
TOP_K = backend.SOP_RETRIEVAL_K


def _section_numbers(document) -> set[str]:
    metadata_section = document.metadata.get("section")
    if metadata_section:
        section_match = re.match(r"\s*(\d+)\.", str(metadata_section))
        if section_match:
            return {section_match.group(1)}
    return set(re.findall(r"(?m)^\s*(\d+)\.\s+[^\n]+", document.page_content))


def _baseline_store():
    """Recreate the former whole-document 900/120 chunking baseline."""
    docs = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).create_documents(
        [backend.read_sop(str(SOP_PATH))], metadatas=[{"source": SOP_PATH.name}]
    )
    return FAISS.from_documents(docs, HuggingFaceEmbeddings(model_name=backend.SOP_EMBEDDING_MODEL))


def _score_store(store, cases: list[dict], *, use_mmr: bool) -> dict:
    precision, recall, reciprocal_rank = [], [], []
    scored_cases = [case for case in cases if case["expected_sections"]]
    for case in scored_cases:
        if use_mmr:
            docs = store.max_marginal_relevance_search(
                case["question"], k=min(TOP_K, store.index.ntotal),
                fetch_k=min(max(TOP_K, backend.SOP_MMR_FETCH_K), store.index.ntotal), lambda_mult=0.7,
            )
        else:
            docs = store.similarity_search(case["question"], k=min(TOP_K, store.index.ntotal))
        expected = set(case["expected_sections"])
        doc_sections = [_section_numbers(document) for document in docs]
        relevant = [bool(sections & expected) for sections in doc_sections]
        precision.append(sum(relevant) / TOP_K)
        found_sections = set().union(*doc_sections) if doc_sections else set()
        recall.append(len(found_sections & expected) / len(expected))
        rank = next((index for index, is_relevant in enumerate(relevant, start=1) if is_relevant), None)
        reciprocal_rank.append(1 / rank if rank is not None else 0.0)
    return {
        "questions": len(scored_cases),
        "precision_at_k": sum(precision) / len(precision),
        "recall_at_k": sum(recall) / len(recall),
        "mrr": sum(reciprocal_rank) / len(reciprocal_rank),
    }


def evaluate() -> dict:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    baseline = _baseline_store()
    improved = backend.build_sop_index(str(SOP_PATH))
    baseline_metrics = _score_store(baseline, cases, use_mmr=False)
    improved_metrics = _score_store(improved, cases, use_mmr=True)
    ambiguous = next(case for case in cases if case["type"] == "ambiguous")
    _, ambiguous_distance = backend.retrieve_sop_documents(improved, ambiguous["question"])
    rejected_ambiguous = ambiguous_distance is not None and ambiguous_distance > backend.SOP_MAX_L2_DISTANCE
    supported_cases = [case for case in cases if case["expected_sections"]]
    supported_retrieval_count = sum(bool(backend.retrieve_sop_documents(improved, case["question"])[0])
                                    for case in supported_cases)
    unrelated = next(case for case in cases if case["type"] == "unrelated")
    unrelated_route = app.ask_atlas(None, improved, unrelated["question"])[0]
    return {
        "dataset_cases": len(cases),
        "answerable_or_documented_absence_cases": baseline_metrics["questions"],
        "baseline": baseline_metrics,
        "improved": improved_metrics,
        "ambiguous_query_distance": ambiguous_distance,
        "ambiguous_query_rejected": rejected_ambiguous,
        "supported_queries_retrieved": supported_retrieval_count,
        "unrelated_query_route": unrelated_route,
        "threshold_squared_l2": backend.SOP_MAX_L2_DISTANCE,
        "baseline_chunks": baseline.index.ntotal,
        "improved_chunks": improved.index.ntotal,
        "top_k": TOP_K,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
