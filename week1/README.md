# Sarvam AI Startup — Week 1: Bilingual NLP Dataset Prep & Leak-Free Baselines

**Candidate:** Akshay Reddy  
**Task:** On-brief NLP dataset preparation, data-pack inventory, and leak-free extractive baseline models (**fully standalone** — zero external folder dependencies).

---

## Why This Design (Coherence & Zero Data Leakage)

1. **Justified Pivot from Tabular Data Pack:** All three provided files (`aiml_user_churn.csv`, `aiml_support_tickets.csv`, `aiml_tech_tests.json`) contain **`0` text/article columns** — and joining support tickets to churn causes exact target leakage (`16/16` ticketed users match `16/16` churned users). Therefore, Week 1 prepares the **on-brief bilingual text summarization corpus** (`data/raw/summarization_corpus_20.json`: 10 English + 10 Hindi articles → **140 sentences**), carried directly into **Week 2**.
2. **Leak-Free ML Baselines:** Sentences are grouped by `article_id` using **5-Fold `GroupKFold`** (16 train articles / 4 held-out test articles per fold), with `StandardScaler` fit strictly inside each fold's scikit-learn `Pipeline`. Sentences from the same article never appear in both train and test.

---

## 1. Provided Data Pack Inventory + On-Brief NLP Corpus

| File | Shape | Nulls | Text Cols | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `aiml_user_churn.csv` | 50 × 11 | 0 | **0** | Tabular churn data (`16/50` churned); excluded from NLP pipeline. |
| `aiml_support_tickets.csv` | 30 × 10 | 4 (`satisfaction_score`) | **0** | Median-imputed (`3.0`) in EDA; all 16 ticketed users overlap churned; excluded. |
| `aiml_tech_tests.json` | 20 × 11 | 6 (`recommended_track`) | **0** | Candidate test scores (`14` pass / `6` fail); analyzed separately in Week 2. |
| `summarization_corpus_20.json` | 20 articles | 0 | **2 (EN+HI)** | **Primary dataset:** 10 English + 10 Hindi articles (140 sentences → `data/processed/sentence_features_140.csv`). |

---

## 2. Leak-Free Baseline Classifiers (140 Sentences, 5-Fold GroupKFold)

| Model | Accuracy (CV) | Precision | Recall | F1 (CV) | ROC-AUC | OOF Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Majority Class)** | 57.1% (±0.0%) | 0.000 | 0.000 | 0.000 (±0.000) | 0.500 | `[[80, 0], [60, 0]]` |
| **Logistic Regression** | 67.9% (±9.3%) | 0.678 | 0.500 | 0.574 (±0.114) | 0.733 | `[[65, 15], [30, 30]]` |
| **Decision Tree (max_depth=3)** | 64.3% (±8.8%) | 0.656 | 0.483 | 0.503 (±0.167) | 0.667 | `[[61, 19], [31, 29]]` |

## 3. Downstream Summarization Baselines (Same 20 Articles → Feeds Week 2)

| Week 1 Method | EN ROUGE-1 | HI ROUGE-1 | Overall ROUGE-1 | ROUGE-2 | ROUGE-L | Articles ≥ 0.35 | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lead-3 Heuristic** | `0.4063` | `0.4106` | **`0.4085`** | `0.1228` | `0.2735` | `17/20` | `0.00 ms` |
| **OOF Decision Tree (max_depth=3)** | `0.4099` | `0.4239` | **`0.4169`** | `0.1258` | `0.2825` | `18/20` | `0.44 ms` |
| **OOF Logistic Regression** | `0.3995` | `0.4483` | **`0.4239`** | `0.1340` | `0.2881` | `18/20` | `0.51 ms` |

Week 2 wraps bilingual summarization into a **FastAPI REST API** with **Swagger `/docs`**, automated unit tests (`tests/test_api.py`), and direct comparison against Week 1's baselines.

---

## Run Standalone

```bash
pip install -r requirements.txt
python week1_dataset_prep_baseline.py
```
