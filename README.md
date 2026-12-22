# Sarvam AI Startup — AI/ML Internship Repository (Revised)

**Candidate:** Akshay Reddy (`gakshayreddy2006-cmd`)  
**Program:** Cynaris 1-Month AI / ML Internship  
**Project:** Bilingual Text Summarization REST API (English + Hindi) with Swagger Docs  

---

## Repository Structure (Coherent Week 1 → Week 2 Pipeline)

| Folder | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :---: |
| [`week1/`](./week1/) | **Week 1 (Revised) — Leakage Audit, Dataset Prep & Baselines** | Justified pivot (`0` text columns in provided files), **leakage audit & ablation** (removed exact `16/16` ticket-join leakage), leak-free 50-fold CV + 70/30 baselines vs Dummy (`68%` → `77.2%` LR / `80.4%` DT), curated 20-article EN+HI corpus (`summarization_corpus_20.json`), **Lead-3 NLP baseline (`0.4085` ROUGE-1)**, notebook, charts, and 1-page PDF. | Revised |
| [`week2/`](./week2/) | **Week 2 (Revised) — FastAPI Summarization API & Evaluation** | Upgrades Week 1's Lead-3 baseline into a **FastAPI REST service** (`TF-IDF + position + MMR`, `/health`, `/summarize`, live Swagger `/docs`), direct **Week 1 → Week 2 delta table** (`+0.0061` ROUGE-1, Hindi `8/10 → 10/10`), zero test-set tuning, latency evidence log, separate `aiml_tech_tests.json` analysis, and 2-page PDF. | Revised |

---

## Key Verified Results

| Stage | Metric | Result | Notes |
| :--- | :--- | :--- | :--- |
| **Week 1 (Tabular Audit)** | Ticket-join leakage | **Detected & removed** | 16/16 ticketed users == 16/16 churned (`AUC = 1.000` rejected) |
| **Week 1 (Leak-Free Tabular)** | 50-fold CV accuracy | **LR `77.2%` / DT `80.4%`** | vs Dummy floor `68.0%` (pre-event account features only) |
| **Week 1 (Primary NLP)** | Lead-3 baseline | **ROUGE-1 `0.4085`** | `17/20` ≥ 0.35 (EN `9/10`, HI `8/10`) |
| **Week 2 (FastAPI Upgrade)** | TF-IDF + MMR API | **ROUGE-1 `0.4145`** | `+0.0061` vs Week 1 (`18/20` ≥ 0.35, HI **`10/10`**) |
| **Week 2 (SLA & Docs)** | Latency / Swagger | **`0.40 ms` mean / `0.66 ms` max** | << `2000 ms` SLA · `/docs` HTTP `200` |
