# Sarvam AI Startup — AI/ML Internship Repository

**Candidate:** Akshay Reddy (`gakshayreddy2006-cmd`)  
**Program:** Cynaris 1-Month AI / ML Internship  
**Project:** Bilingual Text Summarization REST API (English + Hindi) with Swagger Docs  

---

## Repository Structure (Standalone & Coherent Week 1 → Week 2)

| Folder | Milestone | Key Deliverables | Verified Status |
| :--- | :--- | :--- | :---: |
| [`week1/`](./week1/) | **Week 1 — Bilingual NLP Dataset Prep & Leak-Free Baselines** | Standalone `text_utils.py` + pipeline, inventory of 3 provided files (`0` text cols + ticket-churn overlap flagged), `summarization_corpus_20.json` (10 EN + 10 HI → 140 sentences), **5-Fold GroupKFold** baselines (`Dummy` 57.1%, **LR `67.9%` / AUC `0.733`**, `DT` 64.3%), downstream OOF ROUGE-1 (**`0.4239`**), Lead-3 (`0.4085`), notebook, charts, and 1-page PDF. | Standalone Tested (`EXIT 0`) |
| [`week2/`](./week2/) | **Week 2 — FastAPI Summarization API & Evaluation** | FastAPI REST service (`/health`, `/summarize`, live Swagger `/docs`), Devanagari-safe TF-IDF+MMR engine, **automated tests (`tests/test_api.py`, 4/4 passing)**, direct comparison against all 3 Week 1 baselines, 20-article evaluation (`ROUGE-1 = 0.4145`, `18/20` ≥ 0.35, Hindi `10/10`, mean latency `0.41 ms`), separate `aiml_tech_tests.json` analysis, and 2-page PDF. | Tested (`4/4` PASS) |

---

## Key Verified Metrics

- **Week 1 (5-Fold GroupKFold by `article_id`, zero sentence leakage):** Logistic Regression `67.9% ± 9.3%` acc (F1 `0.574`, AUC `0.733`, OOF **ROUGE-1 `0.4239`**) vs Decision Tree `64.3%` (OOF `0.4169`) vs Dummy `57.1%` vs Lead-3 `0.4085`.
- **Week 2 (FastAPI REST API, unsupervised TF-IDF+MMR):** **ROUGE-1 `0.4145`** (`18/20` ≥ 0.35, Hindi `10/10`), latency **`0.41 ms` mean / `0.81 ms` max** (<< `2000 ms` SLA), Swagger `/docs` HTTP `200`, `4/4` unit tests passing.
