# Sarvam AI Startup — Week 2: Text Summarization REST API (FastAPI)

**Role:** AI / ML Intern (1-Month Internship)  
**Candidate:** Akshay  
**Skills Applied:** FastAPI, REST API, Bilingual Summarization (English + Hindi), ROUGE Evaluation, Swagger Docs  

---

## Acceptance Check Verdict

| Acceptance Criterion | Target | Measured Result | Status |
| :--- | :---: | :--- | :---: |
| **API returns summaries under 2 seconds** | `< 2000 ms` | Mean `0.59 ms` · P95 `0.74 ms` · Max `1.06 ms` | **PASS** |
| **ROUGE-1 >= 0.35 on 20 test articles** | `>= 0.3500` | Overall `0.4145` (EN: `0.4094`, HI: `0.4196`) · `18/20` ≥ 0.35 | **PASS** |
| **3–5 sentence summaries** | `3–5` | `20/20` valid (3 sentences each) | **PASS** |
| **Swagger docs live (`/docs`)** | HTTP `200` | `/docs` returned HTTP `200` | **PASS** |

---

## Aggregate Metric Table

| Subset | Articles | Mean ROUGE-1 | Mean ROUGE-2 | Mean ROUGE-L | Mean Latency (ms) | Max Latency (ms) | Articles ≥ 0.35 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | 10 | `0.4094` | `0.1239` | `0.2951` | `0.52` | `1.06` | `8/10` |
| **Hindi (`hi`)** | 10 | `0.4196` | `0.1284` | `0.2703` | `0.65` | `0.73` | `10/10` |
| **Overall (`en+hi`)** | **20** | **`0.4145`** | **`0.1261`** | **`0.2827`** | **`0.59`** | **`1.06`** | **`18/20`** |

<details>
<summary>Full 20-Article Evaluation Table</summary>

| ID | Lang | Topic | Sents | Latency (ms) | ROUGE-1 | ROUGE-2 | ROUGE-L | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ART01 | EN | Indian Regional Language AI | 3 | 1.06 | 0.4603 | 0.2258 | 0.3968 | PASS |
| ART02 | EN | UPI Digital Payments | 3 | 0.50 | 0.4154 | 0.1875 | 0.3077 | PASS |
| ART03 | EN | ISRO Space Missions | 3 | 0.49 | 0.4800 | 0.1301 | 0.3520 | PASS |
| ART04 | EN | Renewable Energy Transition | 3 | 0.44 | 0.3761 | 0.0174 | 0.2735 | PASS |
| ART05 | EN | Healthcare Diagnostics AI | 3 | 0.50 | 0.4202 | 0.1197 | 0.2857 | PASS |
| ART06 | EN | Modern Indian Railways | 3 | 0.45 | 0.3478 | 0.1239 | 0.2783 | CHECK |
| ART07 | EN | Monsoon & Precision Agriculture | 3 | 0.45 | 0.3364 | 0.0571 | 0.2243 | CHECK |
| ART08 | EN | Cybersecurity & Data Privacy | 3 | 0.47 | 0.4545 | 0.1296 | 0.2909 | PASS |
| ART09 | EN | Open-Source AI Education | 3 | 0.47 | 0.4299 | 0.1714 | 0.2804 | PASS |
| ART10 | EN | Urban Electric Mobility | 3 | 0.41 | 0.3738 | 0.0762 | 0.2617 | PASS |
| ART11 | HI | भारतीय क्षेत्रीय भाषा एआई | 3 | 0.66 | 0.3692 | 0.0625 | 0.2154 | PASS |
| ART12 | HI | यूपीआई डिजिटल भुगतान | 3 | 0.68 | 0.3852 | 0.1504 | 0.2815 | PASS |
| ART13 | HI | इसरो अंतरिक्ष मिशन | 3 | 0.73 | 0.5113 | 0.1679 | 0.3459 | PASS |
| ART14 | HI | नवीकरणीय ऊर्जा | 3 | 0.62 | 0.4361 | 0.1679 | 0.3308 | PASS |
| ART15 | HI | स्वास्थ्य सेवा में एआई | 3 | 0.68 | 0.3566 | 0.1102 | 0.2791 | PASS |
| ART16 | HI | भारतीय रेलवे का आधुनिकीकरण | 3 | 0.65 | 0.4531 | 0.1587 | 0.2656 | PASS |
| ART17 | HI | मानसून और स्मार्ट खेती | 3 | 0.55 | 0.4426 | 0.1167 | 0.2787 | PASS |
| ART18 | HI | साइबर सुरक्षा और डेटा गोपनीयता | 3 | 0.67 | 0.4068 | 0.1552 | 0.2542 | PASS |
| ART19 | HI | ओपन-सोर्स एआई शिक्षा | 3 | 0.69 | 0.3826 | 0.1239 | 0.2609 | PASS |
| ART20 | HI | शहरी इलेक्ट्रिक परिवहन | 3 | 0.54 | 0.4522 | 0.0708 | 0.1913 | PASS |

</details>

---

## How to Run Locally & Open Swagger Docs

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Health Check:** `GET http://127.0.0.1:8000/health`
- **Summarize Endpoint:** `POST http://127.0.0.1:8000/summarize`

Example request:
```json
{
  "text": "Long English or Hindi article text here...",
  "language": "auto",
  "num_sentences": 3
}
```

To reproduce the full 20-article benchmark, `aiml_tech_tests.json` analysis, and charts:
```bash
python evaluate.py
```

---

## Working Evidence & Relevant Data Notes

- **API Evidence Log:** See `metrics/week2_api_evidence.json` (timestamped UTC `2026-12-22T06:56:47.178006+00:00`) and `metrics/week2_metric_table.csv`.
- **`aiml_tech_tests.json` Analysis:** `20` candidate assessment records (`14` passed / `70.0%`, `6` failed, `6` nulls in `recommended_track`). Exported to `metrics/tech_tests_summary.csv` and plotted in `charts/week2_tech_tests_eda.png`. Because it contains no articles or reference summaries, it is reported separately from the ROUGE benchmark.

## Results & Limitations

- **Why CPU extractive summarization first:** A TF-IDF + lead-position + MMR redundancy-penalty engine handles both English and Devanagari Hindi (`।` sentence splits & matra-safe tokenization) in single-digit milliseconds with zero GPU cost.
- **Limitation 1 (Extractive vs Abstractive):** Sentences are extracted rather than paraphrased. Optional HuggingFace integration (`USE_HF=true`) is reserved for Week 3 GPU benchmarking (e.g., DistilBART / IndicBART / mT5-small).
- **Limitation 2 (Benchmark Size):** Because the provided data pack lacks a summarization corpus, `data/test_articles_20.json` contains 20 curated articles (10 EN + 10 HI) created for this evaluation. Production release should evaluate on 100+ external news articles (e.g., XL-Sum / IndicNLP).
- **Limitation 3 (Measured Latency):** Latencies were measured via in-process FastAPI endpoint + Pydantic validation (`uvicorn` adds a few ms locally). Public cloud network RTT and concurrency should be tested in Weeks 3–4.
