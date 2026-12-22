# Sarvam AI Startup — Week 1 (Revised): Leakage Audit, Dataset Prep & Coherent Baselines

**Candidate:** Akshay Reddy  
**Status:** Revised per HR review feedback (leak-free evaluation + direct Week 1 → Week 2 NLP coherence)

---

## What Changed in This Revision (Addressing HR Review)

1. **Removed 100% accuracy leakage red flag:**
   - Audited and proved exact post-outcome target leakage in the previous naive merge: all **16/16 users in `aiml_support_tickets.csv` are the exact 16/16 churned users** (0 retained users have tickets → artificial `ROC-AUC = 1.000`).
   - Removed all ticket-join and behavioral proxy features from the primary tabular baseline.
   - Re-ran evaluation using **Repeated Stratified 5-Fold CV (`10 × 5 = 50 folds`)** and a **70/30 stratified hold-out split (`35 train / 15 test`)**, benchmarked against a **Dummy majority-class floor (`68.0%`)**.
2. **Established coherent Week 1 → Week 2 NLP scope + justified pivot:**
   - Verified all 3 provided datasets contain **`0` text/article columns**, documenting why none can train or evaluate a text summarization API.
   - Added and preprocessed `data/raw/summarization_corpus_20.json` (**10 English + 10 Hindi articles**) inside **Week 1** and ran a **Lead-3 extractive summarization baseline** (`ROUGE-1 = 0.4085`), which Week 2's FastAPI TF-IDF+MMR API directly upgrades.

---

## 1. Tabular Leakage Audit & Ablation (50-Fold Repeated Stratified CV)

| Feature Regime / Model | Features | CV Accuracy | CV F1 | CV ROC-AUC | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Dummy (Majority Class) | 0 | 68.0% (±4.0%) | 0.000 | 0.500 | Baseline floor (predicts churned=0 always) |
| Pre-Event Account Only [LR] | 4 | 77.2% (±11.3%) | 0.603 | 0.833 | RECOMMENDED leak-free Week 1 baseline (no behavioral/ticket proxies) |
| Pre-Event Account Only [DT d=3] | 4 | 80.4% (±9.8%) | 0.607 | 0.835 | RECOMMENDED leak-free tree baseline (no behavioral/ticket proxies) |
| Behavioral Proxies (no tickets) [LR] | 8 | 95.2% (±7.0%) | 0.893 | 0.998 | High separability warning (r=+0.87 tickets, +0.83 last_login) |
| REJECTED: Ticket-Joined [LR] | 11 | 98.0% (±4.0%) | 0.962 | 1.000 | LEAKED: ticket presence == churned (16/16 exact identity) |

### Leak-Free 70/30 Hold-Out Split (35 train / 15 test; `age, gender_F, plan_type_ord, monthly_charge` only)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 80.0% | 0.67 | 0.80 | 0.73 | 0.95 | `[[8, 2], [1, 4]]` |
| **Decision Tree (`max_depth=3`)** | 93.3% | 1.00 | 0.80 | 0.89 | 0.97 | `[[10, 0], [1, 4]]` |

---

## 2. Primary Sarvam AI NLP Baseline (Lead-3 — Feeds Directly Into Week 2)

| Subset | Articles | Mean ROUGE-1 | Mean ROUGE-2 | Mean ROUGE-L | Mean Latency | Articles ≥ 0.35 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | 10 | `0.4063` | `0.1225` | `0.2864` | `0.48 ms` | `9/10` |
| **Hindi (`hi`)** | 10 | `0.4106` | `0.1230` | `0.2607` | `0.62 ms` | `8/10` |
| **Overall (`en+hi`)** | **20** | **`0.4085`** | **`0.1228`** | **`0.2735`** | **`0.55 ms`** | **`17/20`** |

Week 2 upgrades this exact **Lead-3** baseline into a **FastAPI REST API** using a bilingual **TF-IDF + lead-position + MMR redundancy-penalty** scorer with live **Swagger `/docs`**.

---

## How to Reproduce

```bash
pip install -r requirements.txt
python week1_dataset_prep_baseline.py
```
