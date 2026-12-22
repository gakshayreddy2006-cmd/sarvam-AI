"""
Sarvam AI Startup — Week 1 (Fully Standalone & On-Brief):
Dataset Preparation, Data-Pack Inventory, and Leak-Free NLP Extractive Baselines.

Zero external sibling-folder dependencies: runs cleanly from inside `week1/`
or an extracted `Week1_SarvamAI_Submission.zip`.

What this script does:
  1. Inventories all 3 provided data pack files (`aiml_user_churn.csv`,
     `aiml_support_tickets.csv`, `aiml_tech_tests.json`) + documents why
     none of them contain article/summary text (0 text columns) and notes
     that naive churn+ticket joining creates exact post-outcome leakage.
  2. Prepares the on-brief bilingual summarization dataset
     (`data/raw/summarization_corpus_20.json`: 10 EN + 10 HI articles -> 140 sentences),
     handles categorical encoding (`lang_hi`), extracts sentence-level numeric
     features, and saves `data/processed/sentence_features_140.csv`.
  3. Trains **leak-free baseline models** (Dummy majority floor, Logistic Regression
     with StandardScaler inside Pipeline, and Decision Tree max_depth=3) using
     **5-Fold GroupKFold grouped by `article_id`** so sentences from the same
     article NEVER appear in both train and test folds.
  4. Computes downstream **out-of-fold ROUGE-1 / ROUGE-2 / ROUGE-L** for:
       - Lead-3 extractive baseline (non-ML heuristic)
       - GroupKFold Out-of-Fold Logistic Regression selector
       - GroupKFold Out-of-Fold Decision Tree selector
  5. Exports clean metrics JSON, CSVs, and publication-ready charts.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Avoid Matplotlib cache warnings when user AppData is read-only
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from text_utils import compute_rouge, split_sentences, tokenize

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "charts"
METRICS_DIR = ROOT / "metrics"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROC_DIR, CHARTS_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def inventory_data_pack() -> tuple[list[dict], dict]:
    """Inventory the 3 provided tabular files + the on-brief bilingual NLP corpus."""
    churn = pd.read_csv(RAW_DIR / "aiml_user_churn.csv")
    tickets = pd.read_csv(RAW_DIR / "aiml_support_tickets.csv", keep_default_na=True)
    tech = pd.DataFrame(json.loads((RAW_DIR / "aiml_tech_tests.json").read_text(encoding="utf-8")))
    articles = json.loads((RAW_DIR / "summarization_corpus_20.json").read_text(encoding="utf-8"))

    # Quick tabular quality & leakage note (documented, not used as NLP target)
    churned_users = set(churn.loc[churn["churned"] == 1, "user_id"])
    ticket_users = set(tickets["user_id"])

    # Clean tickets standalone (impute 4 NULL satisfaction_score with median)
    t_clean = tickets.copy()
    sat_median = float(t_clean["satisfaction_score"].median())
    t_clean["is_unresolved"] = (t_clean["resolved"].str.lower() == "no").astype(int)
    t_clean["satisfaction_score"] = t_clean["satisfaction_score"].fillna(sat_median)
    t_clean.to_csv(PROC_DIR / "support_tickets_cleaned.csv", index=False)

    # Corpus stats
    en_count = sum(1 for a in articles if a["language"] == "en")
    hi_count = sum(1 for a in articles if a["language"] == "hi")
    art_words = [len(tokenize(a["article"], lang=a["language"], keep_stopwords=True)) for a in articles]
    ref_words = [len(tokenize(a["reference_summary"], lang=a["language"], keep_stopwords=True)) for a in articles]
    art_sents = [len(split_sentences(a["article"])) for a in articles]

    inventory = {
        "aiml_user_churn.csv": {
            "rows": int(churn.shape[0]),
            "cols": int(churn.shape[1]),
            "null_total": int(churn.isna().sum().sum()),
            "text_article_cols": 0,
            "summary_note": (
                f"32.0% churn ({int(churn['churned'].sum())}/50); plans: "
                f"{churn['plan_type'].value_counts().to_dict()}. Tabular only — no articles."
            ),
        },
        "aiml_support_tickets.csv": {
            "rows": int(tickets.shape[0]),
            "cols": int(tickets.shape[1]),
            "null_total": int(tickets.isna().sum().sum()),
            "null_col": "satisfaction_score (4 unresolved tickets; median-imputed to 3.0)",
            "text_article_cols": 0,
            "leakage_warning": (
                f"All {len(ticket_users)} ticketed users match the exact "
                f"{len(churned_users)} churned users (100% overlap: {churned_users == ticket_users}). "
                "Excluded from modeling to prevent target leakage."
            ),
        },
        "aiml_tech_tests.json": {
            "rows": int(tech.shape[0]),
            "cols": int(tech.shape[1]),
            "null_total": int(tech.isna().sum().sum()),
            "null_col": "recommended_track (6 failed candidates)",
            "text_article_cols": 0,
            "summary_note": f"{int(tech['pass'].sum())} pass / {int((~tech['pass']).sum())} fail candidate scores; no articles.",
        },
        "summarization_corpus_20.json": {
            "rows": len(articles),
            "english_articles": en_count,
            "hindi_articles": hi_count,
            "null_total": 0,
            "text_article_cols": 2,
            "avg_article_words": round(float(np.mean(art_words)), 1),
            "avg_reference_words": round(float(np.mean(ref_words)), 1),
            "avg_article_sentences": round(float(np.mean(art_sents)), 1),
            "summary_note": "Primary on-brief bilingual NLP corpus carried directly into Week 2 FastAPI API.",
        },
    }
    return articles, inventory


def build_sentence_dataset(articles: list[dict]) -> pd.DataFrame:
    """
    Transform the 20 bilingual articles into a clean, leak-free sentence-level
    feature matrix (140 sentences) for extractive summarization modeling.
    Target label: 1 if sentence is among the article's top-3 oracle ROUGE-1 matches
    to the reference summary, else 0.
    """
    rows = []
    for art in articles:
        lang = art["language"]
        sents = split_sentences(art["article"])
        # Oracle extractive target (used ONLY as training label y, never as feature X)
        oracle_scores = [
            (i, compute_rouge(s, art["reference_summary"], lang=lang)["rouge1_f1"])
            for i, s in enumerate(sents)
        ]
        top3 = {i for i, _ in sorted(oracle_scores, key=lambda x: x[1], reverse=True)[:3]}

        # Unsupervised sentence features derived purely from the input article
        all_toks = tokenize(art["article"], lang=lang, keep_stopwords=False)
        tf = {w: all_toks.count(w) for w in set(all_toks)}
        max_tf = max(tf.values()) if tf else 1

        for i, sent in enumerate(sents):
            toks = tokenize(sent, lang=lang, keep_stopwords=False)
            raw_toks = tokenize(sent, lang=lang, keep_stopwords=True)
            rows.append({
                "article_id": art["id"],
                "language": lang,
                "sentence_idx": i,
                "lang_hi": 1 if lang == "hi" else 0,
                "rel_pos": round(i / max(len(sents) - 1, 1), 4),
                "is_first": 1 if i == 0 else 0,
                "is_last": 1 if i == len(sents) - 1 else 0,
                "word_count": len(raw_toks),
                "content_ratio": round(len(toks) / max(len(raw_toks), 1), 4),
                "mean_norm_tf": round(float(np.mean([tf.get(w, 0) / max_tf for w in toks])), 4) if toks else 0.0,
                "digit_count": sum(ch.isdigit() for ch in sent),
                "label_selected": 1 if i in top3 else 0,
            })

    df = pd.DataFrame(rows)
    df.to_csv(PROC_DIR / "sentence_features_140.csv", index=False)
    return df


def evaluate_groupkfold_baselines(df: pd.DataFrame, articles: list[dict]) -> dict:
    """
    Evaluate sentence-importance classifiers using 5-Fold GroupKFold grouped by
    `article_id` (16 train articles / 4 held-out test articles per fold).
    Guarantees ZERO sentence leakage across train/test splits.
    """
    feature_cols = [
        "lang_hi",
        "rel_pos",
        "is_first",
        "is_last",
        "word_count",
        "content_ratio",
        "mean_norm_tf",
        "digit_count",
    ]
    X = df[feature_cols]
    y = df["label_selected"]
    groups = df["article_id"]
    gkf = GroupKFold(n_splits=5)

    models = {
        "Dummy (Majority Class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree (max_depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    }

    prec_scorer = make_scorer(precision_score, zero_division=0)
    rec_scorer = make_scorer(recall_score, zero_division=0)
    f1_scorer = make_scorer(f1_score, zero_division=0)
    clf_metrics = {}
    for name, model in models.items():
        acc = cross_val_score(model, X, y, groups=groups, cv=gkf, scoring="accuracy")
        f1 = cross_val_score(model, X, y, groups=groups, cv=gkf, scoring=f1_scorer)
        prec = cross_val_score(model, X, y, groups=groups, cv=gkf, scoring=prec_scorer)
        rec = cross_val_score(model, X, y, groups=groups, cv=gkf, scoring=rec_scorer)
        auc = np.array([0.5]) if "Dummy" in name else cross_val_score(model, X, y, groups=groups, cv=gkf, scoring="roc_auc")
        oof_preds = cross_val_predict(model, X, y, groups=groups, cv=gkf)
        cm = confusion_matrix(y, oof_preds).tolist()
        clf_metrics[name] = {
            "cv_scheme": "5-Fold GroupKFold (by article_id)",
            "accuracy_mean": round(float(acc.mean()), 4),
            "accuracy_std": round(float(acc.std()), 4),
            "precision_mean": round(float(prec.mean()), 4),
            "recall_mean": round(float(rec.mean()), 4),
            "f1_mean": round(float(f1.mean()), 4),
            "f1_std": round(float(f1.std()), 4),
            "roc_auc_mean": round(float(auc.mean()), 4),
            "oof_confusion_matrix": cm,
        }

    # Downstream extractive summarization ROUGE evaluation (strictly out-of-fold!)
    def eval_selector(probs: np.ndarray | None, method_name: str) -> tuple[dict, pd.DataFrame]:
        rows = []
        for art in articles:
            sents = split_sentences(art["article"])
            t0 = time.perf_counter()
            if probs is None:
                # Lead-3 non-ML heuristic
                idx = list(range(min(3, len(sents))))
            else:
                sub = df.loc[df["article_id"] == art["id"]].copy()
                sub["score"] = probs[sub.index]
                idx = sorted(sub.sort_values("score", ascending=False)["sentence_idx"].head(3).tolist())
            summary = " ".join(sents[i] for i in idx)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rg = compute_rouge(summary, art["reference_summary"], lang=art["language"])
            rows.append({
                "article_id": art["id"],
                "language": art["language"],
                "method": method_name,
                "latency_ms": lat_ms,
                "rouge1_f1": rg["rouge1_f1"],
                "rouge2_f1": rg["rouge2_f1"],
                "rougeL_f1": rg["rougeL_f1"],
                "ge_035": rg["rouge1_f1"] >= 0.35,
            })
        rdf = pd.DataFrame(rows)

        def pack(sub: pd.DataFrame) -> dict:
            return {
                "count": int(len(sub)),
                "mean_rouge1_f1": round(float(sub["rouge1_f1"].mean()), 4),
                "mean_rouge2_f1": round(float(sub["rouge2_f1"].mean()), 4),
                "mean_rougeL_f1": round(float(sub["rougeL_f1"].mean()), 4),
                "mean_latency_ms": round(float(sub["latency_ms"].mean()), 3),
                "articles_ge_035": int(sub["ge_035"].sum()),
            }

        return {
            "overall": pack(rdf),
            "english": pack(rdf[rdf["language"] == "en"]),
            "hindi": pack(rdf[rdf["language"] == "hi"]),
        }, rdf

    lead3_res, lead3_df = eval_selector(None, "Lead-3 Heuristic")
    lead3_df.to_csv(METRICS_DIR / "week1_lead3_baseline.csv", index=False)

    # Strictly out-of-fold probabilities for LR and DT
    lr_probs = np.zeros(len(df))
    dt_probs = np.zeros(len(df))
    for tr_idx, te_idx in gkf.split(X, y, groups):
        lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        lr_pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        lr_probs[te_idx] = lr_pipe.predict_proba(X.iloc[te_idx])[:, 1]

        dt_clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt_clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        dt_probs[te_idx] = dt_clf.predict_proba(X.iloc[te_idx])[:, 1]

    lr_sum_res, lr_df = eval_selector(lr_probs, "OOF Logistic Regression")
    dt_sum_res, dt_df = eval_selector(dt_probs, "OOF Decision Tree (d=3)")
    pd.concat([lead3_df, lr_df, dt_df], ignore_index=True).to_csv(
        METRICS_DIR / "week1_summarization_baselines.csv", index=False
    )

    return {
        "feature_cols": feature_cols,
        "sentence_count": int(len(df)),
        "label_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "sentence_classifiers_groupkfold": clf_metrics,
        "downstream_summarization_rouge": {
            "Lead-3 Heuristic": lead3_res,
            "OOF Logistic Regression": lr_sum_res,
            "OOF Decision Tree (max_depth=3)": dt_sum_res,
        },
        "validation_guarantee": (
            "5-Fold GroupKFold grouped by article_id ensures zero sentences from the "
            "same article appear in both train and test folds."
        ),
    }


def make_charts(res: dict) -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Sentence classifier metrics + LR OOF Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.05), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    cm_dict = res["sentence_classifiers_groupkfold"]
    names = ["Dummy\n(Majority)", "Logistic\nRegression", "Decision Tree\n(max_depth=3)"]
    keys = list(cm_dict.keys())
    accs = [cm_dict[k]["accuracy_mean"] * 100 for k in keys]
    f1s = [cm_dict[k]["f1_mean"] * 100 for k in keys]
    x = np.arange(len(keys))
    b1 = axes[0].bar(x - 0.18, accs, width=0.35, color="#0F766E", label="Accuracy (%)")
    b2 = axes[0].bar(x + 0.18, f1s, width=0.35, color="#2563EB", label="F1 Score (x100)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylim(0, 95)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Leak-Free 5-Fold GroupKFold Baselines (140 Sentences)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", fontsize=7.2)

    cm = np.array(cm_dict["Logistic Regression"]["oof_confusion_matrix"])
    lr_acc = cm_dict["Logistic Regression"]["accuracy_mean"] * 100
    lr_auc = cm_dict["Logistic Regression"]["roc_auc_mean"]
    axes[1].imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred 0", "Pred 1"])
    axes[1].set_yticklabels(["True 0", "True 1"])
    axes[1].set_title(f"OOF LR Confusion Matrix (n=140)\nAcc={lr_acc:.1f}% | AUC={lr_auc:.3f}", fontweight="bold")
    for r in range(2):
        for c in range(2):
            v = cm[r, c]
            axes[1].text(c, r, str(v), ha="center", va="center", fontsize=12, fontweight="bold",
                         color="white" if v > cm.max() / 2 else "#0F172A")

    plt.tight_layout(pad=1.5)
    fig.savefig(CHARTS_DIR / "week1_groupkfold_baselines.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Downstream ROUGE-1 / ROUGE-L / ROUGE-2 comparison across Week 1 baselines
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 2.75), dpi=180)
    fig.patch.set_facecolor("white")

    ds = res["downstream_summarization_rouge"]
    m_keys = ["Lead-3 Heuristic", "OOF Decision Tree (max_depth=3)", "OOF Logistic Regression"]
    m_labels = ["Lead-3\nHeuristic", "OOF Decision\nTree (d=3)", "OOF Logistic\nRegression"]
    r1 = [ds[k]["overall"]["mean_rouge1_f1"] for k in m_keys]
    rl = [ds[k]["overall"]["mean_rougeL_f1"] for k in m_keys]
    r2 = [ds[k]["overall"]["mean_rouge2_f1"] for k in m_keys]
    x = np.arange(len(m_keys))
    axes[0].bar(x - 0.24, r1, width=0.24, color="#0D9488", label="ROUGE-1")
    axes[0].bar(x, rl, width=0.24, color="#2563EB", label="ROUGE-L")
    axes[0].bar(x + 0.24, r2, width=0.24, color="#64748B", label="ROUGE-2")
    axes[0].axhline(0.35, color="#DC2626", linestyle="--", linewidth=1.2, label="Target 0.35")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels, fontsize=7.8)
    axes[0].set_ylim(0, 0.56)
    axes[0].set_ylabel("F1 Score")
    axes[0].set_title("Week 1 Summarization Baselines (20 EN+HI Articles)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    for idx, val in enumerate(r1):
        axes[0].text(idx - 0.24, val + 0.015, f"{val:.3f}", ha="center", fontsize=6.8)

    # Right panel: EN vs HI ROUGE-1 for OOF LR vs Lead-3
    langs = ["English (n=10)", "Hindi (n=10)", "Overall (n=20)"]
    l3_vals = [ds["Lead-3 Heuristic"]["english"]["mean_rouge1_f1"], ds["Lead-3 Heuristic"]["hindi"]["mean_rouge1_f1"], ds["Lead-3 Heuristic"]["overall"]["mean_rouge1_f1"]]
    lr_vals = [ds["OOF Logistic Regression"]["english"]["mean_rouge1_f1"], ds["OOF Logistic Regression"]["hindi"]["mean_rouge1_f1"], ds["OOF Logistic Regression"]["overall"]["mean_rouge1_f1"]]
    xl = np.arange(3)
    axes[1].bar(xl - 0.18, l3_vals, width=0.34, color="#94A3B8", label="Lead-3")
    axes[1].bar(xl + 0.18, lr_vals, width=0.34, color="#0F766E", label="OOF LR")
    axes[1].axhline(0.35, color="#DC2626", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(langs, fontsize=8)
    axes[1].set_ylim(0, 0.62)
    axes[1].set_ylabel("ROUGE-1 F1")
    axes[1].set_title("ROUGE-1 by Language: Lead-3 vs OOF LR", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    for idx, val in enumerate(lr_vals):
        axes[1].text(idx + 0.18, val + 0.014, f"{val:.3f}", ha="center", fontsize=6.8, fontweight="bold")

    plt.tight_layout(pad=1.5)
    fig.savefig(CHARTS_DIR / "week1_nlp_rouge_baselines.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    articles, inventory = inventory_data_pack()
    df_sent = build_sentence_dataset(articles)
    baseline_res = evaluate_groupkfold_baselines(df_sent, articles)
    make_charts(baseline_res)

    out = {
        "inventory": inventory,
        "nlp_baselines": baseline_res,
    }
    (METRICS_DIR / "week1_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== WEEK 1 STANDALONE PIPELINE COMPLETE ===")
    print("Sentence classifiers (5-Fold GroupKFold):")
    print(json.dumps(baseline_res["sentence_classifiers_groupkfold"], indent=2))
    print("Downstream ROUGE (Lead-3 vs OOF DT vs OOF LR):")
    print(json.dumps({k: v["overall"] for k, v in baseline_res["downstream_summarization_rouge"].items()}, indent=2))


if __name__ == "__main__":
    main()
