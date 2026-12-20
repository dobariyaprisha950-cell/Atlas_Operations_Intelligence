# Atlas Operations Intelligence Assistant

An AI-powered Operations Intelligence application that combines Retrieval-Augmented Generation (RAG), structured data analysis using Pandas, and automated HTML report delivery through n8n.

## Project Overview

Atlas Operations Intelligence Assistant helps users analyze operational data, retrieve information from Standard Operating Procedure (SOP) documents, generate performance reports, and deliver reports through automated email workflows.

## Project Objectives

- Analyze operational datasets using Pandas.
- Answer questions using uploaded PDF and TXT documents.
- Implement RAG-based document retrieval.
- Generate accurate, document-grounded AI responses.
- Calculate important operational business metrics.
- Generate structured HTML performance reports.
- Automate report delivery using n8n webhooks and email integration.

## Project Structure

```text
Atlas_Operations_Intelligence/
│
├── app.py
├── backend.py
├── rag_evaluation.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── FINAL_COMPLETION_REPORT.md
├── RAG_AI_ASSISTANT_AUDIT.md
│
├── sample_data/
│   ├── operations_issues.csv
│   └── operations_sop.pdf
│
├── screenshots/
│   ├── 01_app_interface.png
│   ├── 02_rag_answer.png
│   ├── 03_data_analysis.png
│   ├── 04_html_report.png
│   ├── 05_n8n_workflow.png
│   ├── 06_n8n_execution.png
│   ├── 07_email_received.png
│   └── 08_error_handling.png
│
└── tests/
    ├── data/
    │   └── rag_evaluation_dataset.json
    ├── test_dashboard_ui.py
    ├── test_data_processing.py
    ├── test_deepseek_adapter.py
    ├── test_gemini_workflow.py
    ├── test_integrations.py
    ├── test_rag_audit.py
    ├── test_rag_evaluation_dataset.py
    └── test_sop_persistence.py
```

## Technologies Used

- Python
- Gradio
- Pandas
- LangChain
- Retrieval-Augmented Generation (RAG)
- FAISS / Vector Search
- Gemini API
- DeepSeek API
- n8n
- HTML
- SMTP / Email Integration

## Key Features

### 1. Operations Data Analysis
- Upload CSV and Excel datasets.
- Calculate operational performance metrics.
- Perform trend and comparative analysis.
- Generate meaningful business findings.

### 2. RAG-Based AI Assistant
- Upload PDF and TXT documents.
- Extract and chunk document content.
- Generate embeddings and store vectors.
- Retrieve relevant document context.
- Generate document-grounded answers.
- Handle questions when information is unavailable.

### 3. HTML Performance Report
- Generate structured HTML reports.
- Include reporting periods and business metrics.
- Display important operational findings.
- Prepare reports for email delivery.

### 4. n8n Email Automation
- Send report details through an HTTP POST webhook.
- Validate incoming requests.
- Process valid email requests.
- Deliver formatted HTML reports.
- Handle invalid requests and failures.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dobariyaprisha950-cell/Atlas_Operations_Intelligence.git
cd Atlas_Operations_Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using `.env.example` as the template.

Configure the required API keys and webhook URL.

Never commit actual API keys, passwords, or tokens to GitHub.

### 5. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

## Sample Input Files

The repository includes:

- `sample_data/operations_issues.csv` – Sample operational dataset.
- `sample_data/operations_sop.pdf` – Reference SOP document.

These files can be used to test data analysis and document-based question answering.

## Example Questions

1. What is the total number of operational issues?
2. Which region has the highest number of issues?
3. What are the monthly operational trends?
4. What does the SOP document specify about issue escalation?
5. What is the recommended procedure for unresolved operational issues?

## n8n Workflow Configuration

The n8n workflow handles automated report delivery.

Expected workflow structure:

```text
Webhook
   |
   v
IF / ELSE Validation
   |
   ├── Valid Request
   │       |
   │       v
   │   Send Email
   │
   └── Invalid Request
           |
           v
       Error Response
```

Configure the webhook URL in the application's `.env` file.

The workflow validates the recipient email and report content before sending the HTML report.

Refer to the screenshots folder for workflow and execution evidence.

## Project Screenshots

### 1. Application Interface

![Application Interface](screenshots/01_app_interface.png)

### 2. RAG Question Answering

![RAG Answer](screenshots/02_rag_answer.png)

### 3. Operations Data Analysis

![Data Analysis](screenshots/03_data_analysis.png)

### 4. HTML Performance Report

![HTML Report](screenshots/04_html_report.png)

### 5. n8n Workflow

![n8n Workflow](screenshots/05_n8n_workflow.png)

### 6. n8n Workflow Execution

![n8n Execution](screenshots/06_n8n_execution.png)

### 7. Email Received

![Email Received](screenshots/07_email_received.png)

### 8. Error Handling

![Error Handling](screenshots/08_error_handling.png)

## Testing

Run the automated test suite:

```bash
pytest -v
```

The project includes tests for:

- Dashboard functionality.
- Data processing.
- Gemini and DeepSeek integrations.
- RAG evaluation.
- SOP persistence.
- Integration and error handling.

Live API and email functionality should also be verified with valid service credentials.

## Configuration and Security

- API keys are configured through environment variables.
- `.env` is excluded from Git tracking.
- `.env.example` contains configuration placeholders.
- Sensitive credentials must not be included in screenshots, videos, or public repository files.

## Known Limitations

- AI response quality depends on document quality and retrieval relevance.
- External AI services require valid API credentials and network connectivity.
- Email delivery depends on correct n8n and SMTP configuration.
- Results depend on the quality and completeness of uploaded datasets.

## 15-Minute Video Explanation

**Video Link:** [Watch Project Explanation](YOUR_VIDEO_LINK_HERE)

The video will demonstrate:

- Business problem and project objectives.
- Application architecture.
- RAG implementation and document question answering.
- Pandas-based operational metrics.
- Additional data analysis.
- HTML report generation.
- n8n workflow and email delivery.
- Testing, error handling, and security.
- Project limitations and future improvements.

## GitHub Repository

[Atlas Operations Intelligence Assistant](https://github.com/dobariyaprisha950-cell/Atlas_Operations_Intelligence)

## Final Deliverable

The GitHub repository contains the project source code, sample data, dependencies, configuration template, documentation, screenshots, tests, and the project explanation video link.

**Project:** Atlas Operations Intelligence Assistant