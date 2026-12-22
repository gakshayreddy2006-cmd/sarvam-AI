# Sarvam AI Startup — AI/ML Internship Repository

**Candidate:** Akshay Reddy (`gakshayreddy2006-cmd`)  
**Program:** Cynaris 1-Month AI / ML Internship  
**Project:** Bilingual Text Summarization REST API (English + Hindi) with Swagger Docs  

---

## Repository Structure

| Folder | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :---: |
| [`week1/`](./week1/) | **Week 1 — Dataset Prep + Baseline** | Restated brief, 3-file data pack inventory, 4-week acceptance mapping, cleaned & merged dataset (`churn_tickets_cleaned.csv`), Logistic Regression & Decision Tree baselines, notebook, charts, and 1-page PDF (`Week1_Summary_Report.pdf`). | Complete |
| [`week2/`](./week2/) | **Week 2 — FastAPI Summarization API & Evaluation** | FastAPI REST service (`/health`, `/summarize`, live Swagger `/docs`), English + Hindi extractive engine, 20-article evaluation (`10 EN + 10 HI`), latency evidence log, `aiml_tech_tests.json` analysis, metric CSV, charts, notebook, and PDF report (`Week2_Evaluation_Report.pdf`). | Complete |

---

## Acceptance Criteria Snapshot

| Criterion | Target | Measured Result (Week 2) | Status |
| :--- | :---: | :--- | :---: |
| **API returns summaries under 2 seconds** | `< 2000 ms` | Mean `0.59 ms` · P95 `0.74 ms` · Max `1.06 ms` (in-process CPU) | PASS |
| **ROUGE-1 ≥ 0.35 on 20 test articles** | `>= 0.3500` | Overall `0.4145` (EN: `0.4094`, HI: `0.4196`; `18/20` articles ≥ 0.35) | PASS |
| **Swagger docs live** | `/docs` (HTTP `200`) | Registered OpenAPI routes: `/`, `/health`, `/summarize` | PASS |
| **Code on GitHub** | Public/accessible repo | This repository (`week1/` and `week2/` separated cleanly) | PASS |

## Quick Start (Week 2 API)

```bash
cd week2
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open **Swagger UI** at `http://127.0.0.1:8000/docs`.
