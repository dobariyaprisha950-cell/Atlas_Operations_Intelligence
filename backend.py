"""Atlas data validation, analytics, RAG, reporting, and webhook services."""
from __future__ import annotations

import os
import hashlib
import json
import tempfile
import re
import logging
import threading
import time
import unicodedata
from functools import lru_cache
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from dotenv import dotenv_values, load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=PROJECT_ENV_PATH, override=False)

REQUIRED_COLUMNS = ["issue_id", "reported_at", "region", "team", "issue_category", "priority", "status", "resolution_time_hours", "issue_description"]
REQUIRED_TEXT_COLUMNS = ["issue_id", "region", "team", "issue_category", "priority", "status", "issue_description"]
STATUSES = {"Open", "In Progress", "Resolved", "Closed"}
PRIORITIES = {"Low", "Medium", "High", "Critical"}
MISSING_SOP = "The requested information could not be verified from the uploaded Operations SOP."
UNAVAILABLE_AVERAGE = "Average resolution time is unavailable because no completed issues have valid resolution-time values."
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
SOP_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SOP_CHUNK_SIZE = 900
SOP_CHUNK_OVERLAP = 120
SOP_RETRIEVAL_K = 2
SOP_MMR_FETCH_K = 12
# Empirically separates all 10 section-grounded evaluation prompts (max 1.15)
# from the ambiguous prompt (1.53) with this demo model and squared-L2 FAISS index.
SOP_MAX_L2_DISTANCE = 1.35
SOP_INDEX_DIRECTORY = Path(__file__).resolve().parent / "vector_store"
_INDEX_LOCK = threading.Lock()
_SEND_LOCK = threading.Lock()
_RECENT_SUBMISSIONS: dict[str, float] = {}
_GEMINI_PROBE_LOCK = threading.Lock()
_GEMINI_PROBE_LAST_AT = 0.0
_GEMINI_PROBE_LAST_RESULT: tuple[bool, str] | None = None


def _gemini_error_message(exc: Exception) -> str:
    """Map Gemini/LangChain errors to safe, actionable UI messages."""
    if isinstance(exc, ModuleNotFoundError):
        missing = getattr(exc, "name", None)
        if missing and re.fullmatch(r"[A-Za-z0-9_.]+", missing):
            return (f"Gemini could not start because Python module '{missing}' is missing from the active "
                    "environment. Install the project requirements with that environment's Python, then restart Atlas.")
        return "Gemini could not start because a required Python module is missing from the active environment. Install the project requirements and restart Atlas."
    if isinstance(exc, requests.exceptions.ConnectionError) or "connection" in type(exc).__name__.lower():
        return ("Gemini could not connect to Google's API endpoint. Check outbound HTTPS access, firewall, "
                "or proxy settings. No API response was received; this does not indicate an invalid API key.")
    status = getattr(exc, "code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        status = int(status)
    except (TypeError, ValueError):
        status_text = str(status or "").lower()
        status = 504 if "deadline" in type(exc).__name__.lower() or "deadline_exceeded" in status_text else None
    if status == 429:
        return "Gemini returned HTTP 429 (rate limit or quota). Check Google AI Studio quota and retry later."
    if status in {401, 403}:
        return f"Gemini returned HTTP {status} (authentication or permission denied). Check GEMINI_API_KEY/GOOGLE_API_KEY and model access."
    if status == 404:
        return f"Gemini returned HTTP 404 for the configured model {GEMINI_MODEL_ID}. Confirm model availability and key access."
    if status == 504 or "deadline" in type(exc).__name__.lower():
        return "Gemini returned HTTP 504 (DeadlineExceeded). This indicates a request/network gateway timeout, not an invalid-key response. Check outbound HTTPS access to generativelanguage.googleapis.com and any firewall or proxy."
    if status == 408 or isinstance(exc, TimeoutError):
        return f"Gemini request timed out ({type(exc).__name__}, HTTP {status or 'status unavailable'}). Check network latency and retry."
    return f"Gemini request failed ({type(exc).__name__}, HTTP {status or 'status unavailable'}). Check network access and Gemini service configuration."


def get_gemini_api_key() -> str:
    """GEMINI_API_KEY wins; GOOGLE_API_KEY remains a backward-compatible fallback."""
    return (os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip())


def get_llm_provider() -> str:
    provider = os.getenv("ATLAS_LLM_PROVIDER", "gemini").strip().lower()
    if provider not in {"gemini", "deepseek"}:
        raise ValueError("ATLAS_LLM_PROVIDER must be gemini or deepseek.")
    return provider


def get_active_model_key() -> str:
    if get_llm_provider() == "deepseek":
        return os.getenv("DEEPSEEK_API_KEY", "").strip()
    return get_gemini_api_key()


def _deepseek_error_message(exc: Exception) -> str:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return "DeepSeek returned HTTP 429. Check quota and retry later."
    if status in {401, 403}:
        return f"DeepSeek returned HTTP {status}. Check DEEPSEEK_API_KEY and account access."
    if isinstance(exc, requests.exceptions.Timeout):
        return "The DeepSeek request timed out. Check connectivity and retry."
    if status:
        return f"DeepSeek returned HTTP {status}. Check service availability and configuration."
    return f"DeepSeek could not complete the request ({type(exc).__name__})."


@lru_cache(maxsize=1)
def _get_deepseek_chain():
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    def complete(prompt):
        key = get_active_model_key()
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is not configured.")
        messages = [{"role": "system" if message.type == "system" else "user", "content": message.content}
                    for message in prompt.to_messages()]
        response = requests.post("https://api.deepseek.com/chat/completions",
                                 headers={"Authorization": f"Bearer {key}"},
                                 json={"model": "deepseek-flash", "messages": messages, "stream": False},
                                 timeout=30)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("DeepSeek returned an empty response.")
        return content.strip()

    return ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{question}")]) | RunnableLambda(complete)


def _invoke_atlas_model(system_prompt: str, user_prompt: str) -> str:
    if get_llm_provider() == "deepseek":
        return _get_deepseek_chain().invoke({"system": system_prompt, "question": user_prompt})
    return _invoke_gemini(system_prompt, user_prompt)


def _active_model_error(exc: Exception) -> str:
    return _deepseek_error_message(exc) if get_llm_provider() == "deepseek" else _gemini_error_message(exc)


def _missing_model_config() -> str:
    if get_llm_provider() == "deepseek":
        return "Configure DEEPSEEK_API_KEY in .env to enable DeepSeek answers."
    return "Configure GEMINI_API_KEY (or GOOGLE_API_KEY) in .env to enable Gemini answers."


@lru_cache(maxsize=1)
def get_gemini_client():
    """Return one shared LangChain Gemini client configured from .env."""
    key = get_gemini_api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not configured.")
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL_ID,
        api_key=key,
        temperature=0,
        # LangChain 2.1's tenacity wrapper uses stop_after_attempt(retries),
        # so 2 means one initial request plus at most one backoff retry.
        retries=2,
        request_timeout=20,
        api_transport="rest",
    )


def test_gemini_connectivity() -> tuple[bool, str]:
    """Make one bounded, low-payload request and return safe diagnostic text."""
    global _GEMINI_PROBE_LAST_AT, _GEMINI_PROBE_LAST_RESULT
    from langchain_core.messages import HumanMessage, SystemMessage
    if not get_gemini_api_key():
        return False, "GEMINI_API_KEY or GOOGLE_API_KEY is not configured."
    with _GEMINI_PROBE_LOCK:
        now = time.monotonic()
        if _GEMINI_PROBE_LAST_RESULT and now - _GEMINI_PROBE_LAST_AT < 60:
            return _GEMINI_PROBE_LAST_RESULT[0], "Connectivity was tested recently; " + _GEMINI_PROBE_LAST_RESULT[1]
        _GEMINI_PROBE_LAST_AT = now
        try:
            response = get_gemini_client().invoke([
                SystemMessage(content="Reply with exactly: Atlas Gemini connection OK"),
                HumanMessage(content="Connectivity test"),
            ])
            content = getattr(response, "content", None)
            has_text = isinstance(content, str) and bool(content.strip())
            result = (True, "Gemini API responded successfully.") if has_text else (False, "Gemini returned an empty or unsupported response.")
        except Exception as exc:
            result = (False, _gemini_error_message(exc))
        _GEMINI_PROBE_LAST_RESULT = result
        return result


def test_active_model_connectivity() -> tuple[bool, str]:
    """Run one small request against the provider selected for chat and reports."""
    try:
        if get_llm_provider() == "gemini":
            return test_gemini_connectivity()
        if not get_active_model_key():
            return False, _missing_model_config()
        response = _invoke_atlas_model("Reply with exactly: Atlas AI connection OK", "Connectivity test")
        if not isinstance(response, str) or not response.strip():
            return False, "The selected AI provider returned an empty response."
        return True, "DeepSeek API responded successfully."
    except Exception as exc:
        try:
            return False, _active_model_error(exc)
        except ValueError:
            return False, str(exc)


def _invoke_gemini(system_prompt: str, user_prompt: str) -> str:
    """Invoke the singleton client without exposing provider exception details."""
    from langchain_core.messages import HumanMessage, SystemMessage
    response = get_gemini_client().invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])
    text = getattr(response, "content", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini returned an empty or unsupported response.")
    return text.strip()


def load_issues(file_path: str | None) -> tuple[pd.DataFrame | None, dict]:
    if not file_path:
        return None, {"error": "Upload an issue data file to begin."}
    ext = Path(file_path).suffix.lower()
    if ext not in {".csv", ".xlsx", ".xls"}:
        return None, {"error": "Supported operational files are CSV, XLSX, and XLS."}
    try:
        raw = pd.read_csv(file_path) if ext == ".csv" else pd.read_excel(file_path)
    except pd.errors.EmptyDataError:
        return None, {"error": "The CSV file is empty or has no readable header."}
    except pd.errors.ParserError:
        return None, {"error": "The CSV file is malformed and could not be parsed."}
    except Exception as exc:
        return None, {"error": f"Could not read the uploaded file ({type(exc).__name__}). Check that it is a valid, uncorrupted {ext[1:].upper()} file."}
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing_cols = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing_cols:
        return None, {"error": "Missing required columns: " + ", ".join(missing_cols)}

    df = raw.copy()
    # Normalize required text fields before validation so whitespace-only input
    # (spaces, tabs, or line breaks) cannot pass as a meaningful value.
    for column in REQUIRED_TEXT_COLUMNS:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)
    original_time = df["resolution_time_hours"].copy()
    df["reported_at"] = pd.to_datetime(df["reported_at"], errors="coerce")
    df["resolution_time_hours"] = pd.to_numeric(original_time, errors="coerce")
    issue_id = df["issue_id"]
    duplicate = issue_id.notna() & issue_id.ne("") & issue_id.duplicated(keep=False)
    blank_time = original_time.isna() | original_time.astype("string").str.strip().eq("").fillna(False)
    required_blank = df[REQUIRED_TEXT_COLUMNS].isna().any(axis=1)
    checks = pd.DataFrame(index=df.index)
    checks["missing_issue_id"] = issue_id.isna() | issue_id.eq("")
    checks["duplicate_issue_id"] = duplicate
    checks["invalid_date"] = df["reported_at"].isna()
    checks["invalid_status"] = ~df["status"].isin(STATUSES)
    checks["invalid_priority"] = ~df["priority"].isin(PRIORITIES)
    checks["invalid_resolution"] = (
        df["resolution_time_hours"].lt(0)
        | (df["resolution_time_hours"].isna() & ~blank_time)
        | df["resolution_time_hours"].abs().eq(float("inf"))
    )
    checks["missing_required_values"] = required_blank
    good = ~checks.any(axis=1)
    valid = df.loc[good].copy()
    errors = {k: int(v.sum()) for k, v in checks.sum().items() if int(v.sum())}
    missing_cells = raw[REQUIRED_COLUMNS].isna().copy()
    for column in REQUIRED_TEXT_COLUMNS:
        whitespace_only = raw[column].astype("string").str.fullmatch(r"\s*").fillna(False)
        missing_cells[column] = missing_cells[column] | whitespace_only
    summary = {
        "total_records": len(df), "valid_records": int(good.sum()),
        "invalid_records": int((~good).sum()), "duplicate_issue_records": int(duplicate.sum()),
        "missing_values": int(missing_cells.sum().sum()),
        "missing_required_values": int(checks.missing_required_values.sum()),
        "invalid_dates": int(checks.invalid_date.sum()),
        "invalid_statuses": int(checks.invalid_status.sum()),
        "invalid_priorities": int(checks.invalid_priority.sum()),
        "invalid_resolution_values": int(checks.invalid_resolution.sum()),
        "errors": errors,
    }
    return valid, summary


def analyze(df: pd.DataFrame | None) -> dict | None:
    if df is None or df.empty:
        return None
    status = df.groupby("status")["issue_id"].nunique()
    category = df.groupby("issue_category")["issue_id"].nunique().sort_values(ascending=False)
    team = df.groupby("team")["issue_id"].nunique().sort_values(ascending=False)
    completed = df[df.status.isin(["Resolved", "Closed"]) & df.resolution_time_hours.notna()]
    monthly = df.assign(month=df.reported_at.dt.to_period("M").astype(str)).groupby("month").issue_id.nunique()
    regions = df.groupby("region").issue_id.nunique()
    return {
        "total": int(df.issue_id.nunique()), "open": int(status.get("Open", 0)),
        "in_progress": int(status.get("In Progress", 0)), "resolved": int(status.get("Resolved", 0)),
        "closed": int(status.get("Closed", 0)),
        "unresolved": int(status.get("Open", 0) + status.get("In Progress", 0)),
        "average": float(completed.resolution_time_hours.mean()) if not completed.empty else None,
        "categories": category.index[category.eq(category.max())].tolist(),
        "teams": team.index[team.eq(team.max())].tolist(),
        "status": status, "monthly": monthly, "regions": regions,
    }


def _clean_sop_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_sop_pages(path: str) -> list[tuple[int | None, str]]:
    ext = Path(path).suffix.lower()
    if ext == ".txt":
        return [(None, _clean_sop_text(Path(path).read_text(encoding="utf-8")))]
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(number, _clean_sop_text(page.extract_text() or ""))
                for number, page in enumerate(PdfReader(path).pages, start=1)]
    raise ValueError("Upload an SOP in PDF or TXT format.")


def read_sop(path: str) -> str:
    """Extract text from PDF/TXT files while preserving a simple public API."""
    return "\n\n".join(text for _, text in _read_sop_pages(path) if text)


def _split_sop_sections(text: str) -> list[tuple[str, str]]:
    """Keep numbered SOP sections together before applying recursive splitting."""
    heading = re.compile(r"(?m)^\s*(\d+)\.\s+([^\n]+?)\s*$")
    matches = list(heading.finditer(text))
    if not matches:
        return [("Document", text)] if text.strip() else []
    sections: list[tuple[str, str]] = []
    intro = text[:matches[0].start()].strip()
    if intro:
        sections.append(("Overview", intro))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section = f"{match.group(1)}. {match.group(2).strip()}"
        content = text[match.start():end].strip()
        if content:
            sections.append((section, content))
    return sections


def build_sop_index(path: str):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    pages = _read_sop_pages(path)
    if not any(text for _, text in pages):
        raise ValueError("No readable text was found in the SOP document.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=SOP_CHUNK_SIZE, chunk_overlap=SOP_CHUNK_OVERLAP)
    docs = []
    chunk_number = 0
    for page_number, text in pages:
        for section, section_text in _split_sop_sections(text):
            section_docs = splitter.create_documents(
                [section_text],
                metadatas=[{"source": Path(path).name, "section": section, "page": page_number}],
            )
            for document in section_docs:
                document.metadata["chunk"] = chunk_number
                chunk_number += 1
                docs.append(document)
    if not docs:
        raise ValueError("No readable text was found in the SOP document.")
    embeddings = HuggingFaceEmbeddings(model_name=SOP_EMBEDDING_MODEL)
    return FAISS.from_documents(docs, embeddings)


def retrieve_sop_documents(store, question: str) -> tuple[list, float | None]:
    """Apply an empirical distance gate, then MMR for concise diverse context."""
    if store is None:
        return [], None
    query = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question)).strip()
    raw_count = getattr(getattr(store, "index", None), "ntotal", None)
    if not isinstance(raw_count, int):
        return store.similarity_search(query, k=SOP_RETRIEVAL_K), None
    distance: float | None = None
    scored_search = getattr(store, "similarity_search_with_score", None)
    if callable(scored_search):
        nearest = scored_search(query, k=1)
        if not nearest:
            return [], None
        distance = float(nearest[0][1])
        if distance > SOP_MAX_L2_DISTANCE:
            return [], distance
    count = raw_count
    if count < 1:
        return [], distance
    mmr_search = getattr(store, "max_marginal_relevance_search", None)
    if callable(mmr_search):
        docs = mmr_search(
            query,
            k=min(SOP_RETRIEVAL_K, count),
            fetch_k=min(max(SOP_RETRIEVAL_K, SOP_MMR_FETCH_K), count),
            lambda_mult=0.7,
        )
    else:
        docs = store.similarity_search(query, k=SOP_RETRIEVAL_K)
    return docs, distance


def _sop_fingerprint(path: str) -> str:
    source = Path(path)
    digest = hashlib.sha256()
    digest.update(f"v4-sections-mmr:{SOP_CHUNK_SIZE}:{SOP_CHUNK_OVERLAP}:{SOP_RETRIEVAL_K}:{SOP_EMBEDDING_MODEL}:{source.name}:".encode("utf-8"))
    digest.update(source.read_bytes())
    return digest.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_sop_index(path: str, store, directory: Path | None = None) -> None:
    """Persist FAISS vectors, document text, metadata and the uploaded source."""
    import faiss

    root = Path(directory) if directory is not None else SOP_INDEX_DIRECTORY
    fingerprint = _sop_fingerprint(path)
    source_path = Path(path).resolve()
    source_bytes = source_path.read_bytes()
    bundled_sample = Path(__file__).resolve().parent / "sample_data" / source_path.name
    bundled_origin = source_path.name if bundled_sample.exists() and bundled_sample.read_bytes() == source_bytes else None
    with _INDEX_LOCK:
        folder = root / fingerprint
        folder.mkdir(parents=True, exist_ok=True)
        documents = []
        for position in range(store.index.ntotal):
            doc = store.docstore.search(store.index_to_docstore_id[position])
            documents.append({"text": doc.page_content, "metadata": doc.metadata})
        manifest = {
            "version": 4, "model": SOP_EMBEDDING_MODEL, "source_name": source_path.name,
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "bundled_origin": bundled_origin, "documents": documents,
        }
        _atomic_write(folder / "index.faiss", faiss.serialize_index(store.index).tobytes())
        _atomic_write(folder / "documents.json", json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
        _atomic_write(folder / ("source" + source_path.suffix.lower()), source_bytes)
        _atomic_write(root / "current.json", json.dumps({"index": fingerprint}).encode("utf-8"))


def load_saved_sop_index(directory: Path | None = None):
    """Restore the most recently saved local SOP index, or return None if absent."""
    import faiss
    import numpy as np
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    root = Path(directory) if directory is not None else SOP_INDEX_DIRECTORY
    if not (root / "current.json").exists():
        return None
    with _INDEX_LOCK:
        fingerprint = json.loads((root / "current.json").read_text(encoding="utf-8"))["index"]
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("Invalid saved SOP index reference.")
        folder = root / fingerprint
        manifest = json.loads((folder / "documents.json").read_text(encoding="utf-8"))
    if manifest.get("version") in {1, 2, 3} and manifest.get("model") == SOP_EMBEDDING_MODEL:
        legacy_sources = list(folder.glob("source.pdf")) + list(folder.glob("source.txt"))
        legacy_source = legacy_sources[0] if legacy_sources else None
        original_names = {item.get("metadata", {}).get("source") for item in manifest.get("documents", [])}
        bundled_source = next((Path(__file__).resolve().parent / "sample_data" / name
                               for name in original_names if isinstance(name, str)
                               and (Path(__file__).resolve().parent / "sample_data" / name).is_file()), None)
        source_path = bundled_source or legacy_source
        if source_path is None:
            raise ValueError("Older saved SOP index is missing its source document for migration.")
        upgraded = build_sop_index(str(source_path))
        save_sop_index(str(source_path), upgraded, root)
        return upgraded
    with _INDEX_LOCK:
        if manifest.get("version") != 4 or manifest.get("model") != SOP_EMBEDDING_MODEL:
            raise ValueError("Saved SOP index uses an incompatible format or embedding model.")
        index = faiss.deserialize_index(np.frombuffer((folder / "index.faiss").read_bytes(), dtype=np.uint8))
        entries = manifest["documents"]
        if index.ntotal != len(entries) or not entries:
            raise ValueError("Saved SOP index and documents do not match.")
        docs = {str(i): Document(page_content=item["text"], metadata=item["metadata"]) for i, item in enumerate(entries)}
        embeddings = HuggingFaceEmbeddings(model_name=SOP_EMBEDDING_MODEL)
        return FAISS(embedding_function=embeddings, index=index, docstore=InMemoryDocstore(docs),
                     index_to_docstore_id={i: str(i) for i in range(len(entries))})


def answer_sop(store, question: str) -> tuple[str, str]:
    if store is None:
        return "Upload an Operations SOP before asking a procedure question.", ""
    try:
        docs, distance = retrieve_sop_documents(store, question)
    except Exception as exc:
        logger.warning("SOP retrieval failed (%s).", type(exc).__name__)
        return "SOP retrieval failed. Re-upload the document and try again.", ""
    if not docs:
        return MISSING_SOP, ""
    sources = "\n\n".join(
        f"**{doc.metadata.get('source', 'SOP')} · {doc.metadata.get('section', 'Unspecified section')} · "
        f"page {doc.metadata.get('page') or 'not available'}**\n> {doc.page_content}"
        for doc in docs
    )
    if not get_active_model_key():
        return _missing_model_config(), sources
    excerpts = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'SOP')}; section: {doc.metadata.get('section', 'unspecified')}; "
        f"page: {doc.metadata.get('page', 'not available')}]\n{doc.page_content}"
        for doc in docs
    )
    try:
        result = _invoke_atlas_model(
            f"Answer only from the supplied SOP excerpts. Do not use outside knowledge or infer policies. "
            f"Cite the source section and page in your answer when present. Consider all excerpts for a multi-step question. "
            f"If the excerpts do not contain enough evidence, return exactly: {MISSING_SOP}\n\nEXCERPTS:\n{excerpts}",
            question,
        )
    except Exception as exc:
        return _active_model_error(exc), sources
    return result, sources


def answer_operations_question(df: pd.DataFrame | None, question: str) -> str:
    """Answer questions about uploaded operations data from Pandas-derived facts."""
    if df is None or df.empty:
        return "Upload a valid operational dataset to ask questions about operations metrics."
    key = get_active_model_key()
    if not key:
        return _missing_model_config() + " Exact metrics remain available in Operations Analytics."
    a = analyze(df)
    facts = {
        "total_reported_issues": a["total"], "open": a["open"],
        "in_progress": a["in_progress"], "resolved": a["resolved"],
        "closed": a["closed"], "unresolved": a["unresolved"],
        "average_completed_resolution_hours": a["average"],
        "average_unavailable_reason": UNAVAILABLE_AVERAGE if a["average"] is None else None,
        "category_counts": df.groupby("issue_category").issue_id.nunique().sort_values(ascending=False).to_dict(),
        "team_counts": df.groupby("team").issue_id.nunique().sort_values(ascending=False).to_dict(),
        "region_counts": a["regions"].to_dict(), "monthly_counts": a["monthly"].to_dict(),
    }
    try:
        return _invoke_atlas_model(
            "Answer using ONLY the supplied Pandas-computed facts. Never calculate, estimate, or invent operational numbers. "
            "Quote numeric facts as supplied. If facts do not answer the question, say so clearly.",
            f"PANDAS FACTS: {facts}\n\nQUESTION: {question}",
        )
    except Exception as exc:
        # Do not include request/config objects or secret values in user-facing errors.
        return _active_model_error(exc)


def make_html_report(df: pd.DataFrame | None, *, use_gemini: bool = True) -> str:
    if df is None or df.empty:
        raise ValueError("Upload valid issue data before generating a report.")
    a = analyze(df)
    period = f"{df.reported_at.min().date()} – {df.reported_at.max().date()}"
    avg = UNAVAILABLE_AVERAGE if a["average"] is None else f"{a['average']:.2f} hours"
    findings = [
        f"Most frequent recorded category: {', '.join(map(str, a['categories']))}.",
        f"Highest issue volume by team: {', '.join(map(str, a['teams']))}.",
        f"There are {a['unresolved']} unresolved issues ({a['open']} open and {a['in_progress']} in progress).",
    ]
    recommendations = [
        f"Review the {', '.join(map(str, a['categories']))} issue pattern with the relevant operations owners.",
        f"Review the queue of {a['unresolved']} unresolved issues and prioritize follow-up under approved internal procedures.",
    ]
    if use_gemini:
        facts = {
            "kpis": {"total": a["total"], "open": a["open"], "in_progress": a["in_progress"],
                     "resolved": a["resolved"], "closed": a["closed"], "unresolved": a["unresolved"],
                     "average_completed_resolution_hours": a["average"]},
            "category_counts": df.groupby("issue_category").issue_id.nunique().sort_values(ascending=False).to_dict(),
            "team_counts": df.groupby("team").issue_id.nunique().sort_values(ascending=False).to_dict(),
            "region_counts": a["regions"].to_dict(), "monthly_counts": a["monthly"].to_dict(),
        }
        try:
            ai_narrative = _invoke_atlas_model(
                "Write a concise executive summary with KPI explanations, trends, possible anomalies, and recommendations. "
                "Use only the supplied Pandas-computed facts. Do not invent numbers, causes, policies, or procedures. "
                "State clearly when evidence does not support a conclusion.",
                f"AUTHORITATIVE PANDAS FACTS: {facts}",
            )
        except Exception as exc:
            ai_narrative = f"AI report narrative unavailable: {_active_model_error(exc)}"
    else:
        ai_narrative = "AI narrative omitted for offline report-generation checks."
    finding_html = "".join(f"<li>{escape(item)}</li>" for item in findings)
    recommendation_html = "".join(f"<li>{escape(item)}</li>" for item in recommendations)
    ai_narrative_html = escape(ai_narrative).replace("\n", "<br>")
    navy = "#FFFFFF"
    muted = "#FFFFFF"
    border = "#29344d"
    lavender = "#1b2540"
    ink = "#FFFFFF"
    report_bg = "#0b1020"
    surface = "#11182a"
    elevated_surface = "#151e33"
    def data_table(series, first_column):
        body = "".join(
            f'<tr style="background:{surface if index % 2 == 0 else elevated_surface}">'
            f'<td style="padding:11px 14px;background:{surface if index % 2 == 0 else elevated_surface};border-bottom:1px solid {border};color:{ink};'
            f'font-size:14px;line-height:1.5">{escape(str(key))}</td>'
            f'<td style="padding:11px 14px;background:{surface if index % 2 == 0 else elevated_surface};border-bottom:1px solid {border};color:{ink};'
            f'font-size:14px;line-height:1.5;text-align:right;font-weight:700">{int(value)}</td></tr>'
            for index, (key, value) in enumerate(series.items())
        )
        return (f'<table role="table" aria-label="{escape(first_column)} analysis" width="100%" cellpadding="0" cellspacing="0" border="0" '
                f'style="width:100%;border-collapse:collapse;border:1px solid {border};border-radius:8px;overflow:hidden;background:{surface}">'
                f'<thead><tr style="background:{lavender}">'
                f'<th scope="col" align="left" style="padding:11px 14px;background:{lavender};color:{navy};font:700 12px Arial,Helvetica,sans-serif;text-transform:uppercase;letter-spacing:.35px">{escape(first_column)}</th>'
                f'<th scope="col" align="right" style="padding:11px 14px;background:{lavender};color:{navy};font:700 12px Arial,Helvetica,sans-serif;text-transform:uppercase;letter-spacing:.35px">Issues</th>'
                f'</tr></thead><tbody>{body}</tbody></table>')
    def metric_card(label, value):
        return (f'<td class="metric-cell" width="33.33%" valign="top" style="width:33.33%;padding:0 6px 0 0">'
                f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" '
                f'style="width:100%;border:1px solid {border};border-radius:10px;background:{elevated_surface}"><tr><td '
                f'style="padding:16px 14px 17px;text-align:left;background:{elevated_surface}">'
                f'<div style="font:700 12px/1.4 Arial,Helvetica,sans-serif;letter-spacing:.3px;color:{muted};text-transform:uppercase">{label}</div>'
                f'<div class="metric-number" style="font:700 25px/1.25 Arial,Helvetica,sans-serif;color:{navy};padding-top:8px;word-break:break-word">{value}</div>'
                f'</td></tr></table></td>')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Atlas Operations Performance Report</title>
<style>
html body.report-body,html body.report-body *,html body.report-body *::before,html body.report-body *::after{{color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important}}
html body.report-body a,html body.report-body a:link,html body.report-body a:visited,html body.report-body a:hover,html body.report-body a:active{{color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important}}
@media only screen and (max-width:600px){{.email-shell{{width:100%!important}}.email-pad{{padding:22px 18px!important}}.metric-cell{{display:block!important;width:100%!important;padding:0 0 10px!important}}.metric-number{{font-size:23px!important}}}}
@media print{{html body.report-body,html body.report-body *,html body.report-body *::before,html body.report-body *::after{{color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important}}body,.report-bg{{background:{report_bg}!important}}.email-shell,.email-pad,.report-section{{background:{surface}!important}}.email-shell{{width:100%!important;max-width:none!important;border-color:{border}!important;box-shadow:none!important}}.email-pad{{padding:0!important}}.report-section{{page-break-inside:avoid}}}}
</style>
</head><body class="report-body" style="margin:0;padding:0;background:{report_bg};color:{ink};font-family:Arial,Helvetica,sans-serif">
<table role="presentation" class="report-bg" width="100%" cellpadding="0" cellspacing="0" border="0" style="width:100%;background:{report_bg}"><tr><td align="center" style="padding:28px 12px;background:{report_bg}">
<table role="presentation" class="email-shell" width="700" cellpadding="0" cellspacing="0" border="0" style="width:100%;max-width:700px;background:{surface};border:1px solid {border};border-radius:12px;box-shadow:0 5px 22px rgba(0,0,0,.24)">
<tr><td class="email-pad" style="padding:34px 38px 30px;background:{surface};border-top:5px solid #8170bd">
<header style="padding:0 0 20px;background:{surface};border-bottom:1px solid {border}">
<p style="font:700 11px/1.4 Arial,Helvetica,sans-serif;letter-spacing:1.2px;text-transform:uppercase;color:#FFFFFF;margin:0 0 8px">Operations Intelligence · Executive Brief</p>
<h1 style="font:700 28px/1.25 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 12px">Atlas Operations Performance Report</h1>
<p style="font:14px/1.65 Arial,Helvetica,sans-serif;color:{muted};margin:0"><strong style="color:{navy}">Reporting period:</strong> {escape(period)}<br><strong style="color:{navy}">Generated:</strong> {date.today()}</p>
</header>
<main style="padding-top:22px">
<section class="report-section" aria-labelledby="executive-summary" style="margin:0 0 24px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="executive-summary" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 10px">Executive Summary</h2><div style="font:15px/1.75 Arial,Helvetica,sans-serif;color:{ink}">{ai_narrative_html}</div></section>
<section class="report-section" aria-labelledby="kpi-summary" style="margin:0 0 26px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="kpi-summary" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 12px">KPI Summary</h2>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="width:100%;table-layout:fixed;background:{surface}"><tr>
{metric_card('Total Issues', str(a['total']))}{metric_card('Unresolved Issues', str(a['unresolved']))}{metric_card('Average Resolution Time', escape(avg))}
</tr></table></section>
<section class="report-section" aria-labelledby="category-analysis" style="margin:0 0 24px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="category-analysis" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 12px">Category Analysis</h2>{data_table(df.groupby('issue_category').issue_id.nunique().sort_values(ascending=False), 'Category')}</section>
<section class="report-section" aria-labelledby="team-performance" style="margin:0 0 24px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="team-performance" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 12px">Team Performance</h2>{data_table(df.groupby('team').issue_id.nunique().sort_values(ascending=False), 'Team')}</section>
<section class="report-section" aria-labelledby="key-findings" style="margin:0 0 24px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="key-findings" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 10px">Key Findings</h2><ul style="font:14px/1.75 Arial,Helvetica,sans-serif;color:{ink};padding-left:22px;margin:0">{finding_html}</ul></section>
<section class="report-section" aria-labelledby="follow-up-actions" style="margin:0 0 24px;padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="follow-up-actions" style="font:700 18px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 10px">Recommended Follow-up Actions</h2><ul style="font:14px/1.75 Arial,Helvetica,sans-serif;color:{ink};padding-left:22px;margin:0">{recommendation_html}</ul></section>
<section class="report-section" aria-labelledby="data-quality" style="padding:16px;background:{surface};border:1px solid {border};border-radius:10px"><h2 id="data-quality" style="font:700 16px/1.35 Arial,Helvetica,sans-serif;color:{navy};margin:0 0 8px">Data Quality Notes</h2><p style="font:12px/1.7 Arial,Helvetica,sans-serif;color:{muted};margin:0">Counts use valid uploaded records. Resolution averages use completed issues with available numeric values only. AI narrative is limited to the supplied Pandas-computed facts; when unavailable, its status is shown in the executive summary.</p></section>
</main></td></tr></table></td></tr></table></body></html>'''


def has_recent_report_submission(recipient: str, idempotency_key: str) -> bool:
    """Check the process-local duplicate guard before doing expensive report work."""
    fingerprint = __import__("hashlib").sha256((recipient.strip().lower() + "\0" + idempotency_key).encode("utf-8")).hexdigest()
    with _SEND_LOCK:
        now = time.monotonic()
        for key, sent_at in list(_RECENT_SUBMISSIONS.items()):
            if now - sent_at > 120:
                del _RECENT_SUBMISSIONS[key]
        return fingerprint in _RECENT_SUBMISSIONS


def get_n8n_webhook_url() -> str:
    """Read the project webhook setting on demand, falling back to process env.

    The project .env is authoritative when it contains a non-empty URL. This
    prevents a stale Windows/user environment variable from silently selecting
    a different webhook. Process environment remains useful when no .env value
    is configured (for hosted deployments).
    """
    try:
        project_value = dotenv_values(PROJECT_ENV_PATH).get("N8N_WEBHOOK_URL")
    except (OSError, UnicodeError):
        project_value = None
    return str(project_value or os.getenv("N8N_WEBHOOK_URL", "")).strip()


def send_report(recipient: str, html_report: str, idempotency_key: str | None = None) -> str:
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", (recipient or "").strip()):
        return "Invalid recipient email."
    if not html_report or not html_report.strip():
        return "Generate a report before submitting it."
    url = get_n8n_webhook_url()
    if not url:
        return "Configure N8N_WEBHOOK_URL in .env."
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "N8N_WEBHOOK_URL must be a valid HTTP or HTTPS webhook URL."
    if "/webhook-test/" in parsed.path:
        return "N8N_WEBHOOK_URL uses n8n's test webhook. Use the active workflow's Production URL (/webhook/...)."
    if "<html" not in html_report.lower() and "<h1" not in html_report.lower():
        return "The report content does not appear to be valid HTML. Generate the report again."
    stable_input = idempotency_key if idempotency_key is not None else html_report
    fingerprint = __import__("hashlib").sha256((recipient.strip().lower() + "\0" + stable_input).encode("utf-8")).hexdigest()
    payload = {
        "recipient": recipient.strip(),
        "report_title": "Atlas Operations Performance Report",
        "html_report": html_report,
    }
    # Log request metadata only: never log the recipient, full URL, or report HTML.
    endpoint_kind = "production" if "/webhook/" in parsed.path else "other"
    try:
        # Serialize submissions and suppress rapid duplicate clicks for the same report.
        with _SEND_LOCK:
            now = time.monotonic()
            for key, sent_at in list(_RECENT_SUBMISSIONS.items()):
                if now - sent_at > 120:
                    del _RECENT_SUBMISSIONS[key]
            if fingerprint in _RECENT_SUBMISSIONS:
                return "This report was submitted recently; duplicate submission prevented."
            logger.info(
                "Submitting n8n report: method=POST endpoint_kind=%s recipient_present=%s "
                "recipient_valid=true report_title=%s html_chars=%d",
                endpoint_kind, bool(payload["recipient"]), payload["report_title"], len(html_report),
            )
            response = requests.post(url, json=payload, timeout=20)
            try:
                response_payload = response.json()
            except ValueError:
                response_payload = None
            response_fields = sorted(response_payload.keys()) if isinstance(response_payload, dict) else []
            logger.info(
                "n8n response received: status=%s json_object=%s response_fields=%s success=%s email_delivered=%s",
                response.status_code, isinstance(response_payload, dict), response_fields,
                response_payload.get("success") if isinstance(response_payload, dict) else None,
                response_payload.get("email_delivered") if isinstance(response_payload, dict) else None,
            )
            if response.status_code == 404:
                return "n8n returned HTTP 404: production webhook not found. Confirm the workflow is active and the URL path matches its Production Webhook path."
            if not response.ok:
                detail = response_payload.get("message") if isinstance(response_payload, dict) else None
                return f"n8n returned HTTP {response.status_code}: {str(detail)[:240]}" if detail else f"n8n returned HTTP {response.status_code}."
            if isinstance(response_payload, dict) and response_payload.get("success") is False:
                detail = str(response_payload.get("message", "Workflow rejected the report."))[:240]
                return f"n8n workflow error: {detail}"
            _RECENT_SUBMISSIONS[fingerprint] = time.monotonic()
    except requests.Timeout:
        return "Webhook request timed out. Check n8n execution status before retrying to avoid duplicates."
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        return f"Workflow returned an HTTP error (status {status})."
    except requests.RequestException:
        return "Webhook connection failed. Check the n8n URL and availability."
    if isinstance(response_payload, dict) and response_payload.get("email_delivered") is True:
        return "Email delivery confirmed by n8n."
    return "Report request submitted to n8n; email delivery was not confirmed."
