# Sarvam AI Startup — Week 2: FastAPI Summarization API & Evaluation

**Candidate:** Akshay Reddy  
**Coherence:** Directly builds on Week 1's bilingual corpus (`summarization_corpus_20.json`) and baselines (Lead-3, OOF Decision Tree, OOF Logistic Regression).

---

## Week 1 → Week 2 Model Comparison (Same 20 Articles, Zero Leakage)

| Stage / Method | Supervision | EN R-1 | HI R-1 | Overall R-1 | R-2 | R-L | ≥ 0.35 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Week 1: Lead-3 Heuristic** | None | `0.4063` | `0.4106` | `0.4085` | `0.1228` | `0.2735` | `17/20` |
| **Week 1: OOF Decision Tree (d=3)** | GroupKFold (5) | `0.4099` | `0.4239` | `0.4169` | `0.1258` | `0.2825` | `18/20` |
| **Week 1: OOF Logistic Regression** | GroupKFold (5) | `0.3995` | `0.4483` | **`0.4239`** | `0.1340` | `0.2881` | `18/20` |
| **Week 2: FastAPI TF-IDF + MMR** | Unsupervised | **`0.4094`** | **`0.4196`** | `0.4145` | `0.1261` | `0.2827` | **`18/20`** |

## Acceptance Check Verdict

| Criterion | Target | Measured Result | Status |
| :--- | :---: | :--- | :---: |
| **API returns summaries under 2 seconds** | `< 2000 ms` | Mean `0.41 ms` · P95 `0.65 ms` · Max `0.81 ms` | **PASS** |
| **ROUGE-1 >= 0.35 on 20 test articles** | `>= 0.3500` | Overall `0.4145` (`18/20` ≥ 0.35; HI `10/10`) | **PASS** |
| **3–5 sentence summaries** | `3–5` | `20/20` valid (3 sentences each) | **PASS** |
| **Swagger docs & tests** | `/docs` + tests | `/docs` registered (HTTP `200`) · `4/4` unit tests pass | **PASS** |

<details>
<summary>Full 20-Article Metric Table</summary>

| ID | Lang | Topic | Sents | Latency (ms) | ROUGE-1 | ROUGE-2 | ROUGE-L | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ART01 | EN | Indian Regional Language AI | 3 | 0.64 | 0.4603 | 0.2258 | 0.3968 | PASS |
| ART02 | EN | UPI Digital Payments | 3 | 0.36 | 0.4154 | 0.1875 | 0.3077 | PASS |
| ART03 | EN | ISRO Space Missions | 3 | 0.30 | 0.4800 | 0.1301 | 0.3520 | PASS |
| ART04 | EN | Renewable Energy Transition | 3 | 0.28 | 0.3761 | 0.0174 | 0.2735 | PASS |
| ART05 | EN | Healthcare Diagnostics AI | 3 | 0.34 | 0.4202 | 0.1197 | 0.2857 | PASS |
| ART06 | EN | Modern Indian Railways | 3 | 0.28 | 0.3478 | 0.1239 | 0.2783 | CHECK |
| ART07 | EN | Monsoon & Precision Agriculture | 3 | 0.28 | 0.3364 | 0.0571 | 0.2243 | CHECK |
| ART08 | EN | Cybersecurity & Data Privacy | 3 | 0.28 | 0.4545 | 0.1296 | 0.2909 | PASS |
| ART09 | EN | Open-Source AI Education | 3 | 0.29 | 0.4299 | 0.1714 | 0.2804 | PASS |
| ART10 | EN | Urban Electric Mobility | 3 | 0.28 | 0.3738 | 0.0762 | 0.2617 | PASS |
| ART11 | HI | भारतीय क्षेत्रीय भाषा एआई | 3 | 0.46 | 0.3692 | 0.0625 | 0.2154 | PASS |
| ART12 | HI | यूपीआई डिजिटल भुगतान | 3 | 0.81 | 0.3852 | 0.1504 | 0.2815 | PASS |
| ART13 | HI | इसरो अंतरिक्ष मिशन | 3 | 0.56 | 0.5113 | 0.1679 | 0.3459 | PASS |
| ART14 | HI | नवीकरणीय ऊर्जा | 3 | 0.52 | 0.4361 | 0.1679 | 0.3308 | PASS |
| ART15 | HI | स्वास्थ्य सेवा में एआई | 3 | 0.47 | 0.3566 | 0.1102 | 0.2791 | PASS |
| ART16 | HI | भारतीय रेलवे का आधुनिकीकरण | 3 | 0.45 | 0.4531 | 0.1587 | 0.2656 | PASS |
| ART17 | HI | मानसून और स्मार्ट खेती | 3 | 0.37 | 0.4426 | 0.1167 | 0.2787 | PASS |
| ART18 | HI | साइबर सुरक्षा और डेटा गोपनीयता | 3 | 0.42 | 0.4068 | 0.1552 | 0.2542 | PASS |
| ART19 | HI | ओपन-सोर्स एआई शिक्षा | 3 | 0.41 | 0.3826 | 0.1239 | 0.2609 | PASS |
| ART20 | HI | शहरी इलेक्ट्रिक परिवहन | 3 | 0.38 | 0.4522 | 0.0708 | 0.1913 | PASS |

</details>

## Run & Test Locally

```bash
pip install -r requirements.txt
python -m unittest tests/test_api.py -v
python evaluate.py
uvicorn app.main:app --reload --port 8000
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **`aiml_tech_tests.json`:** `20` records (`0` text columns) analyzed separately in `metrics/tech_tests_summary.csv`.
