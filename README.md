# Atlas Operations Intelligence Assistant

Internal operations analytics and reporting application for Northstar Systems. It provides Pandas-based issue data validation and analysis, document-grounded SOP Q&A using Gemini + LangChain + local HuggingFace embeddings + FAISS, HTML reporting, and n8n webhook email automation.

## Requirements

- Python 3.11 (recommended)
- A Google Gemini API key for AI answers
- An active n8n webhook and SMTP credentials configured in n8n for email delivery

## Install and run (Windows PowerShell)

```powershell
cd C:\Users\DELL\Documents\Codex\Atlas_Operations_Intelligence
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python app.py
```

Set `GEMINI_API_KEY` (preferred) or `GOOGLE_API_KEY` (legacy fallback) and `N8N_WEBHOOK_URL` in `.env`. If both Gemini variables are non-empty, `GEMINI_API_KEY` takes precedence. Gemini uses `gemini-3.5-flash-lite` through the shared LangChain client. Never commit `.env`. The first local embedding use may download model files.

For the assignment's DeepSeek option, set `ATLAS_LLM_PROVIDER=deepseek` and supply your own `DEEPSEEK_API_KEY` in `.env`. The default is `gemini`. The DeepSeek adapter uses LangChain prompts and the official `deepseek-flash` chat completions endpoint. Changing providers sends subsequent AI prompts to the selected provider. Live access requires a valid key and outbound connectivity.

## Use

Upload a CSV/XLSX/XLS file with required columns: `issue_id`, `reported_at`, `region`, `team`, `issue_category`, `priority`, `status`, `resolution_time_hours`, `issue_description`. Allowed statuses are Open, In Progress, Resolved, Closed; priorities are Low, Medium, High, Critical. Duplicate IDs and malformed rows are excluded and shown in validation results. Blank resolution times remain blank. Average time includes only completed issues with numeric values.

Upload PDF/TXT SOP files in the assistant tab. Responses are based on retrieved SOP excerpts. The latest uploaded SOP is saved under `vector_store/` and restored when the app opens. Each upload replaces the active index, while earlier saved indexes remain on disk. This is a local shared workspace. Generate reports from validated rows, then submit the report to n8n. The expected webhook JSON is `recipient`, `report_title`, and complete `html_report`. Configure an n8n workflow as Webhook → IF validation → Send Email → Respond to Webhook; keep SMTP secrets in n8n credentials and only confirm delivery if the workflow reports it.

The **Send Report via Email** action generates the current report and submits it to n8n in the same click. Set `N8N_WEBHOOK_URL=http://localhost:5678/webhook/atlas-report` in the project `.env` for the local workflow. The project `.env` value is the centralized source and takes precedence over a process/Windows variable; it is reread for each request. If the project value is missing, the process environment may supply a deployment value; there is no Test URL fallback, and any URL using `/webhook-test/` is rejected with a configuration error. The `.env.example` file contains the same local Production URL. In n8n, activate the workflow, set the Webhook node method to POST and Respond to **Using Respond to Webhook Node**. Validate `recipient` and non-empty `html_report`; only return `{"success":true,"email_delivered":true}` after the email node succeeds. Return an error status and `{"success":false,"message":"..."}` for validation or delivery failures. SMTP credentials stay in n8n Credentials. No workflow export was supplied, so activation, path registration, Respond node settings, and SMTP credentials cannot be verified from this repository.

The assistant routes procedural/SOP questions to FAISS retrieval plus the selected model provider. Other operations questions send only Pandas-computed counts, groupings, and resolution statistics to that provider for an explanation; metrics themselves are computed by Pandas. Report findings and follow-up suggestions are derived deterministically from the current validated dataset.

## Architecture and validation

- `app.py` defines the Gradio tabs, upload callbacks, dashboard views, report preview/download, AI assistant, and email action.
- `backend.py` handles issue ingestion/validation, Pandas analytics, SOP extraction/chunking/embeddings/FAISS retrieval, Gemini/DeepSeek prompts, HTML reports, and the n8n POST request.
- Required text columns are trimmed before validation; empty, whitespace-only, duplicate IDs, malformed dates/statuses/priorities, negative/non-numeric/infinite resolution values are rejected. Blank resolution times are allowed and excluded from completed-time averages.
- Uploaded issue data is summarized in the dashboard and the Data Workspace preview shows up to ten valid rows.
- SOP indexes are split at numbered section boundaries, then recursively split within each section. Chunks retain source, section, PDF page and chunk metadata. Retrieval uses a squared-L2 relevance gate and MMR to return two concise, diverse excerpts. Answers include source section/page labels and are instructed to abstain when excerpts do not support a response.
- SOP indexes are built per uploaded document and saved locally. The sentence-transformer model may be loaded from the local HuggingFace cache or downloaded on first use. The latest index is shared by newly opened sessions and is migrated when the saved format changes.
- The default squared-L2 gate (1.35) was evaluated only against the included synthetic SOP. Check it against a representative evaluation set before using substantially different documents or embedding models.
- Current n8n endpoint configuration is `N8N_WEBHOOK_URL=http://localhost:5678/webhook/atlas-report`. Atlas rejects `/webhook-test/` paths. The repository does not include an n8n workflow export; workflow activation and email-node settings must be verified in n8n itself.

## Tests

Run the offline suite with:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the local retrieval baseline-versus-current evaluation with a cached embedding model:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python rag_evaluation.py
```

The 12-question gold dataset is in `tests/data/rag_evaluation_dataset.json`. Retrieval metrics score expected SOP sections; they do not measure generated-answer accuracy. Live answer faithfulness still requires testing with an available, configured LLM.

The tests use temporary fixtures and mocked external calls. They do not send email or call Gemini/n8n. `pytest` is listed in `requirements.txt`; the audit environment could not install it because outbound package access is blocked. If pytest is installed, `python -m pytest -v` is also available.

The example issue CSV and included SOP are explicitly synthetic demonstration content. Do not interpret them as Northstar operational data or official policies.

The expanded sample CSV contains 84 fictional rows to exercise the assignment metrics: statuses 5 Open, 7 In Progress, 60 Resolved and 12 Closed; monthly counts 25, 30 and 29; regions 19 East, 28 North, 18 South and 19 West. Completed records use a synthetic 22.23-hour resolution value. The PDF describes demo handling guidance and explicitly says it is not approved company policy.

The DeepSeek setting is implemented against the documented `/chat/completions` API and `deepseek-flash` model. The optional DeepSeek adapter is covered by mocked request tests. Live DeepSeek service access has not been tested in this environment.

## Project structure

```text
Atlas_Operations_Intelligence/
├── app.py
├── backend.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── sample_data/
│   ├── operations_issues.csv
│   └── operations_sop.pdf
└── screenshots/
    ├── 01_overview_dashboard.png
    ├── 02_data_workspace.png
    ├── 03_analytics.png
    ├── 04_ai_assistant.png
    ├── 05_sop_upload_and_rag.png
    ├── 06_reports.png
    ├── 07_email_interface.png
    ├── 08_validation_errors.png
    └── 09_responsive_ui.png
```

Screenshots are only evidence when captured from the running application. Gemini and email screenshots must not imply live success unless those services have been verified.

## Security and limitations

Uploaded issue data is session scoped. The latest SOP index persists locally. Gemini or DeepSeek and n8n require external credentials/network access. Avoid sending sensitive data to external services unless approved. The included demo files do not document real policies.
