# Atlas RAG and AI Assistant audit

## Executive result

**PARTIALLY VERIFIED — 63/100.** Atlas creates real local embeddings and searches an in-memory FAISS index. It does not use ChromaDB or persist the index across restarts. The assistant's local callbacks and prompt wiring work in offline tests. A live Gemini answer and browser rendering remain **NOT VERIFIED**. The sample SOP provides limited procedural coverage, and question routing can miss procedural questions.

The score is an evidence-based checklist, not a measured accuracy percentage. Ingestion 15/15, embeddings 15/15, local FAISS 15/15, persistence 5/15 for session-only storage, grounding and routing 10/20, live Gemini 0/15, UI 3/5 for local callback verification. Total 63/100. No credit is awarded for unverified live generation.

## Implementation inspected

Line numbers refer to the current source.

| Location | Role |
| --- | --- |
| `backend.py:209` `read_sop` | UTF-8 TXT or PDF text extraction with pypdf |
| `backend.py:219` `build_sop_index` | Normalize line endings, strip, split, embed and build FAISS |
| `backend.py:231` `answer_sop` | Retrieve up to four chunks, prompt Gemini with excerpts, return sources |
| `backend.py:61`, `:68`, `:86`, `:111` | Key selection, cached client, connectivity probe, response validation |
| `backend.py:256` `answer_operations_question` | Supply Pandas-computed facts to Gemini |
| `app.py:58`, `:94`, `:130`, `:165`, `:170` | Upload callback, question routing, session state and event bindings |
| `requirements.txt:4–10` | LangChain, HuggingFace, sentence-transformers, FAISS and PDF dependencies |

**PASS** for FAISS implementation. `FAISS.from_documents` constructs the index. No ChromaDB initialization or dependency was found. No `save_local`, `load_local` or persistent vector database is used. `vector_store/` is ignored in `.gitignore` but is not an active index location. Chunk text and metadata live in the in-memory LangChain store associated with Gradio session state.

## Ingestion and embeddings

**PASS** for PDF and TXT extraction, chunking and local embedding. The splitter is `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)`. Empty or whitespace-only text is rejected. PDF page text is joined before splitting, so page numbers are not preserved. Metadata contains the uploaded basename as `source` only.

| Document | Extracted characters | Cleaned characters | Chunks and lengths |
| --- | ---: | ---: | --- |
| `sample_data/operations_sop.pdf` | 523 | 523 | 1 × 523 |
| Temporary TXT test document | 2576 | 2575 | 827, 827, 827, 367 |

The PDF has one page. The TXT is a synthetic repeated test document, not operational data. Example metadata is `{"source":"operations_sop.pdf"}`. Chunk overlap is a configured maximum target, and actual boundaries depend on separators.

Real local embeddings were generated using `sentence-transformers/all-MiniLM-L6-v2`, with 384 dimensions. The PDF produced one vector and the TXT four. The model was already cached locally and was tested with offline model settings. The embedding object is constructed on each index build, and repeated uploads regenerate embeddings. Upload processing catches failures and returns a failure message. Loading on a machine without the model cache may require obtaining the model first.

## Storage and restart

**PASS** for in-session search. **NOT IMPLEMENTED** for durable index storage. A local Gradio application was started, the sample PDF uploaded, and SOP processing returned ready. The FAISS index contained one vector. After stopping and restarting the application, reusing the prior session identifier and asking a procedure question returned the request to upload an SOP. There is no disk index to search after restart. A new upload replaces the session's current store.

## Retrieval quality

Real FAISS searches used `similarity_search_with_score(k=4)` against the sample PDF. Each returned the same one chunk from `operations_sop.pdf`. Scores are squared L2 distances, lower is closer, and are not calibrated confidence scores.

| Query | Distance | Support in retrieved text |
| --- | ---: | --- |
| What is the escalation procedure? | 1.3201 | Partial. The demo says to follow manager direction and authorized local policy. It gives no named escalation contacts. |
| What is the procedure for unresolved issues? | 1.4838 | No explicit unresolved-issue procedure. |
| What should the support team do when an issue remains unresolved? | 1.4458 | No explicit support-team procedure. |
| What does the SOP say about issue assignment? | 0.8627 | Partial at most. The sample says to record the team, without assignment rules. |

**PARTIALLY VERIFIED** for retrieval relevance. The sample is demonstration material. Nearest-neighbor retrieval returns chunks even when they do not answer the question. There is no relevance threshold or reranker. No official procedure can be inferred from these results.

## Gemini and assistant flow

**PASS** for offline wiring tests. `get_gemini_client` creates a cached LangChain client with model `gemini-3.5-flash-lite`, REST transport, a 20-second request timeout and two attempts. `test_gemini_connectivity` makes a bounded probe and caches its result for 60 seconds. `answer_sop` sends retrieved excerpts with instructions to decline unsupported answers. `answer_operations_question` supplies computed Pandas facts and instructs the model not to invent numbers. These prompts cannot guarantee factual accuracy. Retrieved source excerpts are displayed separately.

**NOT VERIFIED** for actual Gemini responses. Outbound connectivity to the Gemini host failed with `PermissionError` in this environment. A configured key was present, but no live API generation request was made. Key validity, model access, quota and final generated answers remain unverified. Offline mocked responses test wiring only.

**FAIL** for complete question routing. `ask_atlas` uses keyword matching. Explicit SOP and escalation questions route to retrieval, but the support-team unresolved question above routes to analytics. A weather question also routes to analytics. The analytics prompt asks the model to say when facts are insufficient, but unrelated questions are not independently classified.

**PASS** for empty question, missing SOP, retrieval failure and mocked Gemini deadline handling. The connectivity probe previously converted `None` to text and could report false success. It now rejects empty or unsupported content. No live success is implied by a passing mock.

## Gradio verification

**PASS** for local HTTP 200 and actual Gradio API callback execution. A local client exercised PDF upload, empty question, missing SOP, an SOP question without an available Gemini configuration, dataset upload and an analytics question. The sample CSV loaded five valid rows. The callback returned clear configuration guidance when AI was unavailable. Restart behavior was tested separately.

**NOT VERIFIED** for visual browser interaction. Browser automation initialization failed with `The directory name is invalid. (os error 267)`. Submit and output bindings and `show_progress="full"` are present in `app.py`, but spinner appearance, visual readability and rendered answer placement were not visually confirmed.

## Tests and changes

**PASS** — `.venv\Scripts\python.exe -m unittest discover -s tests -v` ran 46 tests successfully. The original 39 tests passed. Seven new offline tests cover probe responses, routing, empty and missing context, callback errors and mocked Gemini deadlines. Existing tests cover extraction, actual local FAISS retrieval, prompt construction, Pandas facts, report generation and mocked webhook requests. Expected warnings from deliberately corrupt input fixtures were observed. No failed tests remained.

Modified `backend.py` to reject invalid Gemini probe content. Added `tests/test_rag_audit.py` and this report. No dashboard redesign, persistence implementation, webhook changes, real email or video recording was performed.

## Remaining work

### HIGH

- Verify a real Gemini response from an authorized environment with outbound HTTPS and valid credentials. Check a short chat and report narrative without repeatedly invoking the API.
- Improve procedural question routing and add a clear unsupported-question path. Validate answers against approved SOP material rather than relying on the demonstration PDF.
- Evaluate relevance and grounding on representative questions. Add a threshold or other abstention mechanism only after measuring it against relevant and irrelevant examples.

### MEDIUM

- Preserve PDF page metadata for traceable citations. If restart persistence is required, design an explicit save/load lifecycle with safe storage and index versioning.
- Define document update, deletion, duplicate-upload and multi-document behavior if the workflow requires them. Current uploads replace the session index.
- Avoid redundant model initialization and embedding on repeat uploads. Improve upload failure messaging where necessary.
- Recheck the actual browser UI, including loading and error states, when browser automation is available.

### LOW

- Consider reranking or conversation history if evaluation shows a need. Neither is required for basic single-question retrieval.

## In plain language

Atlas uses FAISS, not ChromaDB. Chunks and embeddings are real, and local search works. The chunks are not permanently stored. The assistant's wiring works offline, but a live Gemini answer has not been verified here. Next, verify Gemini from an authorized network and improve routing and grounding using approved SOPs. Add persistence only if keeping documents across restarts is necessary.

## Completion follow-up — 2026-12-20

This section supersedes earlier sample-document counts and persistence findings above.

### Implemented changes

- Added local FAISS save and restore. Each saved index contains serialized vectors, chunk text, source metadata and a copy of the uploaded source file. A fingerprint ties it to source bytes, filename and embedding model. The application restores the latest index when Gradio loads and saves newly uploaded SOPs. `.gitignore` excludes `vector_store/`.
- Expanded procedural question routing for questions about unresolved issues, team responsibility, routing and priorities. Questions without operational or procedure terms now receive an out-of-scope prompt instead of being sent to analytics. Numeric questions stay on the Pandas path.
- Added an optional DeepSeek provider for chat, SOP answers, report narratives and the connection button. It uses LangChain prompt/runnable composition and DeepSeek's documented chat-completions endpoint with model `deepseek-flash`. Selection is through `ATLAS_LLM_PROVIDER=deepseek` and `DEEPSEEK_API_KEY`; Gemini remains the default. The DeepSeek adapter is mocked in offline tests, so live use is **NOT VERIFIED**. [DeepSeek Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/), [DeepSeek API quick start](https://api-docs.deepseek.com/).
- Replaced the small sample CSV with 84 explicitly synthetic training records and replaced the placeholder PDF with an explicitly synthetic training SOP. Sample figures now agree with the assignment figures and are not presented as real company results. The PDF documents example routing, priority and escalation guidance, and states that its policy and contacts are not official.

### Updated verification

| Check | Result | Evidence |
|---|---|---|
| Sample data | **PASS** | 84 total and valid fictional records, no duplicate IDs or invalid rows. Twelve unresolved rows have blank resolution time. |
| Pandas figures | **PASS** | 84 total; 5 Open, 7 In Progress, 60 Resolved, 12 Closed; average 22.23 hours; months 25, 30, 29; regions East 19, North 28, South 18, West 19; Access & Login is top category and IT Support the top team. |
| Independent HTML report | **PASS** | Existing report code generates from dataset-derived values. Report and analytics tests remain green. |
| SOP extraction and chunking | **PASS** | Local PDF extraction returns approximately 3,192 characters. The 900/120 splitter creates four chunks. |
| Embeddings and FAISS | **PASS** | Actual cached `sentence-transformers/all-MiniLM-L6-v2` model produces 384-dimensional vectors and an index with four vectors. |
| SOP retrieval | **PARTIALLY VERIFIED** | Real retrieval returned relevant source chunks for Critical escalation and unresolved-issue queries. For the access/login question, the closest single chunk was not the responsibility line, although top-k included the section with that mapping. FAISS distance is not calibrated confidence. |
| FAISS persistence | **PASS** | Saved the actual sample index and loaded it in a separate Python process with four matching vectors, 384 dimensions and a successful similarity search. After app restart, the Gradio API returned “Saved SOP restored and ready for questions.” |
| Routing | **PASS for covered paths** | Offline regressions verify support-procedure questions use SOP retrieval, numeric unresolved counts use Pandas, and unrelated weather questions do not invoke AI. Keyword routing remains heuristic and needs broader evaluation. |
| Gemini live request | **NOT VERIFIED** | Outbound connection failed with `PermissionError`. Key presence was checked without displaying the value. No Gemini API request was sent after that failure and no live response is claimed. |
| DeepSeek live request | **NOT TESTED** | Adapter, error mapping, SOP-answer and report-narrative paths were tested with mocked responses. No live request was made. |
| Gradio launch and SOP restart | **PASS** | Local Gradio returned HTTP 200. Actual Gradio client calls uploaded the PDF, checked out-of-scope feedback, restarted the app and confirmed saved SOP restoration. |
| n8n and email | **NOT VERIFIED LIVE** | No production webhook or email was called. Existing mocked webhook tests remain in the suite. |
| Offline regression suite | **PASS** | `python -m unittest discover -s tests -v` — 58 passed, 0 failed. Warnings were from tests that intentionally parse corrupt PDF and invalid dates. |
| Screenshots and video | **NOT UPDATED** | This completion pass did not modify screenshot evidence. No video was recorded. |

The completed local feature set scores **70/100** against the supplied rubric: application/UI 14/15, RAG and AI 14/20, data/report 24/25, n8n 14/20, code/docs 4/5 and video 0/15. Remaining gaps include live provider access, authenticated n8n/email verification and the video deliverable. The score does not imply successful live AI or email delivery.
