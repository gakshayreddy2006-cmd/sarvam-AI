# Sarvam AI Startup — Week 1: Dataset Prep + Baseline

**Role:** AI / ML Intern (1-Month Internship)  
**Candidate:** Akshay  
**Client:** Sarvam AI Startup (NLP / Language AI, Bengaluru, 12 employees, Seed funded)  
**Milestone:** Week 1 — Dataset prep + baseline  

---

## Task 1 — Project Brief (Restated in My Own Words)

Sarvam AI Startup needs a lightweight, production-ready **REST API for text summarization** that condenses long articles into **3–5 sentence summaries**. It must support **English** and **one regional Indian language** (selected: **Hindi**), and expose interactive **Swagger/OpenAPI documentation (`/docs`)**.

**Success targets:**
- API returns summaries in **under 2 seconds** (`< 2000 ms`)
- **ROUGE-1 >= 0.35** across **20 test articles**
- Live **Swagger docs**
- Clean, reproducible **code on GitHub**

> **Important Data–Brief Gap Flagged:** The three provided datasets (`aiml_user_churn.csv`, `aiml_support_tickets.csv`, `aiml_tech_tests.json`) are tabular business/assessment datasets containing no long articles or reference summaries. In Week 1, I clean and build a reproducible baseline on the provided tabular pack to fulfill the preprocessing/baseline rubric, and separately document the 20-article bilingual summarization dataset plan for Week 2.

---

## Task 2 — Data Pack Inventory

| File | Rows × Cols | Nulls | Key Statistics | Role |
| :--- | :---: | :---: | :--- | :--- |
| `aiml_user_churn.csv` | 50 × 11 | 0 | `churned`: 16 yes (32.0%) / 34 no. Plans: `basic` (26), `premium` (16), `enterprise` (8). | Primary target dataset for Week 1 baseline |
| `aiml_support_tickets.csv` | 30 × 10 | 4 (`satisfaction_score`) | Linked via `user_id` (16 unique users). Categories: billing (10), technical (10), account (8), feature_request (2). 4 unresolved tickets have `NULL` satisfaction. | Aggregated & left-joined onto churn table |
| `aiml_tech_tests.json` | 20 × 11 | 6 (`recommended_track`) | `pass`: 14 true (70.0%) / 6 false. Tracks: 8 `ml_engineer`, 6 `data_analyst`, 6 `null` (failed). | Separate candidate analytics; excluded from churn baseline |

---

## Task 3 — Mapping 4 Acceptance Criteria to Weeks

| Acceptance Criterion | Week 1 | Week 2 | Week 3 | Week 4 |
| :--- | :--- | :--- | :--- | :--- |
| **API returns summaries < 2s** | Choose regional language (Hindi) & CPU-safe design | Build FastAPI `/summarize` & log latency `< 2000 ms` | Optimize p95 latency & memory footprint | Final load check & report |
| **ROUGE-1 >= 0.35 on 20 articles** | Flag data gap; define 20-article bilingual schema | Evaluate 10 EN + 10 HI articles & export metric table | Tune scoring / test optional HuggingFace models | Lock final held-out results |
| **Swagger docs live** | Draft JSON request/response contract | Serve FastAPI `/docs` & `/health` endpoints | Add Pydantic validation & error handling | Verify live deployment & screenshots |
| **Code on GitHub** | Initialize structure, cleaned data, baseline & PDF | Commit FastAPI API, evaluation script & logs | Add unit tests & optimization experiments | Final README polish & submission |

---

## Preprocessing & Baseline Results

- **Null Handling:** Imputed `4` `NULL` values in `satisfaction_score` using the median (`3.0`) alongside an `is_unresolved` indicator.
- **Merging:** Aggregated support tickets per `user_id` and left-joined onto `aiml_user_churn.csv` (`50` rows, `18` columns, `0` remaining nulls).
- **Encoding & Normalization:** Ordinal-encoded `plan_type` (`basic=0, premium=1, enterprise=2`), binary-encoded `gender_F`, and fit `StandardScaler` only on the training split inside a scikit-learn `Pipeline`.
- **Evaluation Split:** Stratified 80/20 hold-out split (40 train / 10 test) plus **5-fold Stratified Cross-Validation**.

| Model | Hold-Out Accuracy | Precision | Recall | F1 | 5-Fold CV Accuracy | 5-Fold CV F1 | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 100.0% | 1.00 | 1.00 | 1.00 | 98.0% (±4.0%) | 0.97 (±0.06) | `[[7, 0], [0, 3]]` |
| **Decision Tree (`max_depth=3`)** | 100.0% | 1.00 | 1.00 | 1.00 | 94.0% (±8.0%) | 0.86 (±0.20) | `[[7, 0], [0, 3]]` |

### Caveats & Limitations
- Only 50 total rows (10 held-out test rows): each prediction shifts hold-out accuracy by 10 percentage points.
- Support tickets in this synthetic pack only exist for users who churned; real production churn models require strict timestamp cutoffs and larger historical datasets to prevent leakage.

---

## How to Reproduce

```bash
pip install -r requirements.txt
python week1_dataset_prep_baseline.py
```

### Files Included
- `Week1_Summary_Report.pdf` — 1-page executive summary for upload
- `week1_eda_baseline.ipynb` — interactive notebook with outputs
- `week1_dataset_prep_baseline.py` — reproducible pipeline script
- `data/raw/` — original 3 provided files
- `data/processed/churn_tickets_cleaned.csv` — cleaned & encoded dataset
- `charts/` — EDA overview & baseline comparison plots
- `metrics/week1_metrics.json` — machine-readable inventory & baseline metrics
