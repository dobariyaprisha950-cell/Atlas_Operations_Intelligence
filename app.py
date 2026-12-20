"""Atlas Operations Intelligence Assistant - Gradio interface."""
from pathlib import Path
import tempfile
import hashlib
import re


import gradio as gr
import pandas as pd

from backend import (UNAVAILABLE_AVERAGE, analyze, answer_operations_question, answer_sop, build_sop_index,
                     get_n8n_webhook_url, has_recent_report_submission, load_issues,
                     get_active_model_key, get_llm_provider, load_saved_sop_index, make_html_report,
                     save_sop_index, send_report, test_active_model_connectivity)

CSS = """:root{color-scheme:dark;--body-background-fill:#0b1020;--background-fill-primary:#11182a;--background-fill-secondary:#151e33;--block-background-fill:#11182a;--input-background-fill:#0d1425;--border-color-primary:#29344d}
html,body,#root,.gradio-container{background:#0b1020!important;color:#eef2ff!important}.gradio-container{max-width:1480px!important;margin:auto!important;padding:20px!important;--button-secondary-background-fill:linear-gradient(110deg,#6547e8,#287de0)!important;--button-secondary-background-fill-hover:linear-gradient(110deg,#593bd2,#206bc5)!important;--button-secondary-text-color:#fff!important;--table-even-background-fill:#11182a!important;--table-odd-background-fill:#151e33!important;--table-header-background-fill:#1b2540!important;--table-border-color:#34415f!important;--block-label-text-color:#d5def0!important;--input-placeholder-color:#95a3bd!important}
.gradio-container .block,.gradio-container .panel,.gradio-container [role=tabpanel]{background:#11182a!important;color:#eef2ff!important;border-color:#29344d!important;border-radius:14px}
.gradio-container h1,.gradio-container h2,.gradio-container h3,.gradio-container p,.gradio-container label,.gradio-container span,.gradio-container td,.gradio-container th{color:#e8ecf7!important}
.gradio-container input,.gradio-container textarea{background:#0d1425!important;color:#f3f6ff!important;border:1px solid #303c56!important;border-radius:9px!important}.gradio-container input::placeholder,.gradio-container textarea::placeholder{color:#8793aa!important}
.gradio-container button{background:linear-gradient(110deg,#6547e8,#287de0)!important;color:white!important;border:1px solid #735ef0!important;border-radius:9px!important;min-height:42px;font-weight:600}.gradio-container button:hover{filter:brightness(1.15)}
.gradio-container [role=tablist]{background:#0d1425!important;border:1px solid #29344d!important;border-radius:12px;padding:5px;gap:4px}.gradio-container [role=tab],.gradio-container [role=tab] *{background:transparent!important;color:#9aa7bf!important}.gradio-container [role=tab][aria-selected=true],.gradio-container [role=tab][aria-selected=true] *{background:#20294a!important;color:#c9beff!important}
.gradio-container table,.gradio-container th,.gradio-container td{background:#11182a!important;color:#e8ecf7!important;border-color:#29344d!important}.gradio-container svg text{fill:#b9c4d8!important}
.gradio-container table button,.gradio-container table [role=button],.gradio-container .table-wrap button,.gradio-container .table-wrap [role=button],.gradio-container [data-testid="dataframe"] button,.gradio-container [data-testid="dataframe"] [role=button]{background:#11182a!important;background-image:none!important;color:#e8ecf7!important;border:1px solid #29344d!important;border-radius:0!important;min-height:unset;font-weight:500;box-shadow:none!important}
.gradio-container [role=button]:has(input[type=file]){background:#0d1425!important;background-image:none!important;color:#dce5f7!important;border:1px dashed #465274!important;border-radius:13px!important;box-shadow:none!important}.gradio-container button.svelte-edrmkl,button[aria-label="Click to upload or drop files"]{background:#0d1425!important;background-image:none!important;color:#e8ecf7!important;border:1px dashed #465274!important;border-radius:13px!important;box-shadow:none!important;min-height:112px;padding:20px!important}.gradio-container button[aria-label="Click to upload or drop files"] *{color:#e8ecf7!important}.gradio-container button[aria-label="Click to upload or drop files"]:hover{background:#151e33!important;border-color:#6547e8!important;filter:none!important}
.gradio-container [role=button]:has(input[type=file]):hover{background:#151e33!important;filter:none!important}.atlas-summary *{color:#dde5f5!important}
.atlas-header{display:flex;align-items:center;justify-content:space-between;padding:23px 27px;background:linear-gradient(125deg,#171d3a,#11182a 70%)!important;border:1px solid #293451;border-radius:18px;margin-bottom:18px;box-shadow:0 14px 40px #03071266}.atlas-brand{display:flex;align-items:center;gap:14px}.atlas-logo{display:grid;place-items:center;width:48px;height:48px;border-radius:14px;background:linear-gradient(135deg,#795cff,#17c8e5);font-size:24px;font-weight:800;color:#fff!important}.atlas-header h1{margin:0;color:#f4f6ff!important;font-size:24px}.atlas-header p{margin:5px 0 0;color:#9daac2!important}.atlas-pill{padding:8px 12px;border-radius:99px;background:#102b31;color:#59d5c0!important;border:1px solid #20515a;font-size:12px}
.atlas-card{background:#11182a!important;border:1px solid #29344d;border-radius:15px;padding:18px;box-shadow:0 8px 24px #03071233}.atlas-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:12px 0 18px}.atlas-kpi{background:linear-gradient(145deg,#171f35,#11182a);border:1px solid #293651;border-radius:15px;padding:18px}.atlas-label{color:#9aa8c0!important;font-size:12px;letter-spacing:.08em}.atlas-value{font-size:28px;font-weight:750;color:#f5f7ff!important;margin-top:9px}.atlas-accent{color:#47d4e8!important;font-size:11px;margin-top:7px}.atlas-summary{background:#10182b;border:1px solid #263550;border-left:3px solid #26c9df;border-radius:12px;padding:18px;color:#dde5f5!important}.gradio-container [data-testid=file]{background:#0d1425!important;border:1px dashed #3c4b6b!important;border-radius:13px!important}.gradio-container [data-testid=file] *{color:#dce5f7!important}.gradio-container [data-testid=file] button,.gradio-container [data-testid=file] [role=button]{background:linear-gradient(110deg,#6547e8,#287de0)!important;background-image:linear-gradient(110deg,#6547e8,#287de0)!important;color:#fff!important;border:1px solid #735ef0!important;border-radius:8px!important}.gradio-container [data-testid=file] button *,.gradio-container [data-testid=file] [role=button] *{color:#fff!important}.gradio-container input[type=file]::file-selector-button{background:linear-gradient(110deg,#6547e8,#287de0)!important;color:#fff!important;border:1px solid #735ef0!important;border-radius:7px!important;padding:7px 12px!important;font-weight:600!important}.gradio-container table thead,.gradio-container table thead tr,.gradio-container table thead th{background:#11182a!important;color:#e8ecf7!important;border-color:#29344d!important}.gradio-container .atlas-dataframe table thead th,.gradio-container .atlas-dataframe table tbody td{background:#11182a!important;color:#e8ecf7!important;border-color:#29344d!important}.gradio-container .atlas-upload button,.gradio-container .atlas-upload input[type=file]::file-selector-button{background:linear-gradient(110deg,#6547e8,#287de0)!important;background-image:linear-gradient(110deg,#6547e8,#287de0)!important;color:#fff!important;border:1px solid #735ef0!important;border-radius:8px!important;font-weight:600!important}
button.svelte-edrmkl,button[aria-label="Click to upload or drop files"]{background:#0d1425!important;background-image:none!important;color:#e8ecf7!important;border:1px dashed #64748b!important;border-radius:13px!important;min-height:112px!important;padding:20px!important}button[aria-label="Click to upload or drop files"] *{color:#e8ecf7!important}button[aria-label="Click to upload or drop files"]:hover{background:#151e33!important;border-color:#795cff!important}.gradio-container footer,.gradio-container [class*="built-with"],.gradio-container [class*="api-link"],.gradio-container a[href*="gradio.app"]{display:none!important}
@media(max-width:850px){.atlas-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.atlas-pill{display:none}}@media(max-width:520px){.atlas-kpis{gap:8px}.atlas-kpi{padding:13px}.atlas-value{font-size:21px}.gradio-container{padding:8px!important}.atlas-header h1{font-size:19px}}
"""


def _metric_card(label, value, note):
    return f"<div class='atlas-kpi'><div class='atlas-label'>{label}</div><div class='atlas-value'>{value}</div><div class='atlas-accent'>{note}</div></div>"


def dashboard(df):
    a = analyze(df)
    if a is None:
        cards = "".join(_metric_card(name, "—", "Upload data to calculate") for name in ("TOTAL ISSUES", "UNRESOLVED", "RESOLVED", "AVG RESOLUTION TIME"))
        return f"<div class='atlas-kpis'>{cards}</div><div class='atlas-summary'>Upload an operational dataset in Data Workspace to populate this dashboard. No sample metrics are shown as live results.</div>", pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    avg = f"{a['average']:.2f} hrs" if a["average"] is not None else "Unavailable"
    cards = (_metric_card("TOTAL ISSUES", a["total"], "Unique valid issue IDs") +
             _metric_card("UNRESOLVED ISSUES", a["unresolved"], "Open + in progress") +
             _metric_card("RESOLVED ISSUES", a["resolved"] + a["closed"], "Resolved + closed") +
             _metric_card("AVG RESOLUTION TIME", avg, "Completed records only"))
    summary = (f"<div class='atlas-summary'><b>Operational summary</b><br><br>Open {a['open']} &nbsp; · &nbsp; In progress {a['in_progress']} &nbsp; · &nbsp; Resolved {a['resolved']} &nbsp; · &nbsp; Closed {a['closed']}<br><br>Most frequent category: {', '.join(map(str,a['categories']))}<br>Highest workload team: {', '.join(map(str,a['teams']))}</div>")
    return f"<div class='atlas-kpis'>{cards}</div>{summary}", a["status"].rename_axis("Status").reset_index(name="Issues"), a["regions"].rename_axis("Region").reset_index(name="Issues"), a["monthly"].rename_axis("Month").reset_index(name="Issues")


def overview_dashboard(df):
    """Render only the KPI and summary content retained on Overview."""
    return dashboard(df)[0]


def load_data(path):
    frame, summary = load_issues(path)
    msg = summary.get("error") or f"Loaded {summary['valid_records']} valid of {summary['total_records']} records. Invalid rows are excluded from metrics."
    preview = frame.head(10) if frame is not None else pd.DataFrame()
    return frame, msg, summary, preview


def process_sop(path):
    if not path:
        return None, "Upload an SOP document to enable retrieval."
    try:
        store = build_sop_index(path)
        save_sop_index(path, store)
        return store, "SOP indexed, saved and ready for questions."
    except Exception as exc:
        return None, f"SOP processing failed ({type(exc).__name__}). Check the file and retry."


def restore_sop():
    try:
        store = load_saved_sop_index()
        return store, "Saved SOP restored and ready for questions." if store is not None else "No SOP uploaded."
    except Exception as exc:
        return None, f"Saved SOP could not be restored ({type(exc).__name__}). Upload the document again."


def create_report(df):
    if df is None or df.empty:
        return "<div class='atlas-card'>Upload valid issue data before generating a report.</div>", None
    try:
        html = make_html_report(df)
        return html, html
    except Exception as exc:
        return f"<div class='atlas-card'>Report generation failed: {exc}</div>", None


def save_download(html):
    if not html:
        return None
    path = Path(tempfile.gettempdir()) / "atlas_operations_performance_report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def integrations():
    try:
        provider = get_llm_provider().title()
        ai_status = "Configured" if get_active_model_key() else "API key not configured"
        ai_message = f"**AI provider ({provider}):** {ai_status}"
    except ValueError:
        ai_message = "**AI provider:** Invalid ATLAS_LLM_PROVIDER setting. Choose gemini or deepseek."
    return ai_message + "  \n" + ("**n8n:** Webhook configured" if get_n8n_webhook_url() else "**n8n:** Webhook URL not configured")


def test_gemini_ui():
    ok, message = test_active_model_connectivity()
    return ("✅ " if ok else "⚠️ ") + message


def ask_atlas(df, store, question):
    """Route procedural questions to SOP RAG and operational questions to Pandas facts."""
    if not question or not question.strip():
        return "Enter a question to continue.", ""
    text = question.lower()
    terms = ("sop", "procedure", "policy", "escalat", "responsibilit", "priority definition", "who handles", "issue assignment")
    procedural = any(term in text for term in terms) or bool(re.search(
        r"\b(?:what|how)\s+should\b|\b(?:who|which team)\s+(?:is responsible|should|owns|handles|is assigned)\b|"
        r"\b(?:responsible for|priority guidance|priority mean|how (?:do|does|can) (?:i|we|the team) (?:handle|route|assign))\b", text))
    try:
        if procedural:
            if store is None:
                return "Upload an Operations SOP to answer procedural questions.", ""
            return answer_sop(store, question)
        if not re.search(r"\b(?:issues?|tickets?|counts?|status|open|resolved|closed|unresolved|"
                         r"progress|resolution|hours?|categor(?:y|ies)|teams?|regions?|regional|"
                         r"months?|monthly|trends?|workload|priority|critical|performance|data(?:set)?)\b", text):
            return "I can help with operational issue data or documented SOP procedures. Please ask about one of those.", ""
        return answer_operations_question(df, question), "Operational answers use Pandas-computed data facts."
    except Exception:
        return "The assistant could not complete the request. Check the configured service and try again.", ""


def send_latest_report(df, recipient, previous_html):
    """Generate the current dataset report and deliver it with a single action."""
    if df is None or df.empty:
        return previous_html, previous_html, "Upload a valid dataset before sending a report."
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", (recipient or "").strip()):
        return previous_html, previous_html, "Invalid recipient email."
    data_hash = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    submission_key = hashlib.sha256(data_hash + "|".join(map(str, df.columns)).encode("utf-8")).hexdigest()
    if has_recent_report_submission(recipient, submission_key):
        return previous_html, previous_html, "This dataset report was submitted recently; duplicate email prevented."
    try:
        html = make_html_report(df)
    except Exception as exc:
        message = f"Report generation failed: {type(exc).__name__}. Check the dataset and Gemini status."
        return previous_html, previous_html, message
    status = send_report(recipient, html, idempotency_key=submission_key)
    return html, html, status


with gr.Blocks(title="Atlas Operations Intelligence Assistant", theme=gr.themes.Soft(primary_hue="violet", secondary_hue="cyan", neutral_hue="slate"), css=CSS) as demo:
    gr.HTML("<header class='atlas-header'><div class='atlas-brand'><div class='atlas-logo'>A</div><div><h1>Atlas Operations Intelligence</h1><p>AI operations analytics · Northstar Systems</p></div></div><div class='atlas-pill'>● &nbsp; WORKSPACE</div></header>")
    issue_state, rag_state, report_state = gr.State(None), gr.State(None), gr.State(None)

    with gr.Tabs():
        with gr.Tab("◈  Overview Dashboard"):
            gr.Markdown("## Overview dashboard\nCurrent operational performance from validated records.")
            kpis = gr.HTML("Upload an operational file to begin.")
            refresh = gr.Button("Refresh dashboard", variant="primary")
            refresh.click(overview_dashboard, issue_state, kpis)
        with gr.Tab("▤  Data Workspace"):
            gr.Markdown("## Operational data\nUpload a CSV or Excel file. Invalid records are reported and excluded from analysis; the preview shows up to 10 valid rows.")
            data_file = gr.File(label="Issue dataset", file_types=[".csv", ".xlsx", ".xls"], type="filepath", elem_classes="atlas-upload")
            upload_status = gr.Markdown("No dataset uploaded.", elem_classes="atlas-card")
            validation = gr.JSON(label="Validation summary", value={})
            data_preview = gr.Dataframe(label="Valid data preview", interactive=False, elem_classes="atlas-dataframe")
            loaded = data_file.change(load_data, data_file, [issue_state, upload_status, validation, data_preview])
            loaded.then(overview_dashboard, issue_state, kpis)
        with gr.Tab("⌁  Operations Analytics"):
            gr.Markdown("## Analytics detail\nGrouped counts use unique valid issue IDs.")
            analytics_button = gr.Button("Calculate analytics", variant="primary")
            with gr.Row():
                status_table = gr.Dataframe(label="Status analysis", interactive=False, elem_classes="atlas-dataframe")
                region_table = gr.Dataframe(label="Region analysis", interactive=False, elem_classes="atlas-dataframe")
            monthly_table = gr.Dataframe(label="Monthly analysis", interactive=False, elem_classes="atlas-dataframe")
            analytics_button.click(dashboard, issue_state, [kpis, status_table, region_table, monthly_table])
        with gr.Tab("✧  AI Knowledge Assistant"):
            gr.Markdown("## SOP knowledge assistant\nAnswers are grounded in retrieved SOP excerpts.")
            gemini_test = gr.Button("Test AI connection", variant="secondary")
            gemini_test_status = gr.Markdown("Connection has not been tested.", elem_classes="atlas-card")
            gemini_test.click(test_gemini_ui, outputs=gemini_test_status, concurrency_limit=1, show_progress="full")
            sop_file = gr.File(label="Operations SOP", file_types=[".pdf", ".txt"], type="filepath", elem_classes="atlas-upload")
            sop_status = gr.Markdown("No SOP uploaded.", elem_classes="atlas-card")
            demo.load(restore_sop, outputs=[rag_state, sop_status])
            sop_file.change(process_sop, sop_file, [rag_state, sop_status])
            question = gr.Textbox(label="Ask a documented procedure question", lines=2, placeholder="Ask about procedures in your uploaded SOP…")
            ask = gr.Button("Ask assistant", variant="primary")
            response = gr.Markdown(elem_classes="atlas-card")
            sources = gr.Markdown(label="Retrieved excerpts")
            ask.click(ask_atlas, [issue_state, rag_state, question], [response, sources], concurrency_limit=1, show_progress="full")
        with gr.Tab("▧  Performance Reports"):
            gr.Markdown("## Performance report\nGenerate an HTML report directly from validated records.")
            preview = gr.HTML("<div class='atlas-card'>No report generated.</div>")
            generate = gr.Button("Generate HTML report", variant="primary")
            download = gr.DownloadButton("Download report", variant="secondary")
            generate.click(create_report, issue_state, [preview, report_state])
            report_state.change(save_download, report_state, download)
        with gr.Tab("➤  Email Automation"):
            gr.Markdown("## Email automation\nSubmit the generated report to your n8n workflow.")
            gr.Markdown(integrations(), elem_classes="atlas-card")
            recipient = gr.Textbox(label="Recipient email", placeholder="manager@example.com")
            send = gr.Button("Send Report via Email", variant="primary")
            delivery = gr.Markdown("Generate a report before submitting.", elem_classes="atlas-card")
            send.click(send_latest_report, [issue_state, recipient, report_state], [preview, report_state, delivery], concurrency_limit=1, show_progress="full")


if __name__ == "__main__":
    demo.launch(show_api=False)
