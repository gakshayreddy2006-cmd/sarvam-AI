"""
Sarvam AI Startup — Week 1 (REVISED): Dataset Prep, Leakage Audit & Coherent Baselines.

Addresses HR Revision Feedback:
  1. Eliminates the 100% accuracy red flag:
       - Audits and proves exact post-outcome target leakage in the naive ticket join
         (16/16 ticket users == 16/16 churned users).
       - Removes ALL leaky ticket-join and behavioral proxy features from the primary
         tabular baseline.
       - Evaluates with Dummy majority-class baseline + Repeated Stratified 5-Fold CV
         (10 repeats x 5 folds = 50 folds) and a 70/30 stratified hold-out split,
         reporting realistic non-100% accuracy, precision, recall, F1, and ROC-AUC.
  2. Establishes direct Week 1 -> Week 2 project coherence:
       - Documents the justified pivot from tabular data packs (0 article/summary columns)
         to the Sarvam AI bilingual summarization corpus (10 English + 10 Hindi articles).
       - Prepares, validates, and runs the Week 1 Lead-3 extractive summarization baseline
         so Week 2's FastAPI TF-IDF+MMR engine directly builds on and improves Week 1.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "shared_data"
W2_DIR = ROOT.parent / "week2_submission"
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CHARTS_DIR = ROOT / "charts"
METRICS_DIR = ROOT / "metrics"

# Reuse the exact Unicode-safe tokenizer/sentence-splitter/ROUGE functions used in Week 2
sys.path.insert(0, str(W2_DIR))
from app.summarizer import compute_rouge, split_sentences, tokenize  # noqa: E402


def setup_dirs() -> None:
    for d in (RAW_DIR, PROC_DIR, CHARTS_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for fname in ("aiml_user_churn.csv", "aiml_support_tickets.csv", "aiml_tech_tests.json"):
        src = SHARED / fname
        if src.exists():
            shutil.copy2(src, RAW_DIR / fname)
    # Place the bilingual summarization corpus directly inside Week 1 raw data too
    nlp_src = W2_DIR / "data" / "test_articles_20.json"
    if nlp_src.exists():
        shutil.copy2(nlp_src, RAW_DIR / "summarization_corpus_20.json")


def load_and_inventory() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict]:
    churn = pd.read_csv(RAW_DIR / "aiml_user_churn.csv")
    tickets = pd.read_csv(RAW_DIR / "aiml_support_tickets.csv", keep_default_na=True)
    tech = pd.DataFrame(json.loads((RAW_DIR / "aiml_tech_tests.json").read_text(encoding="utf-8")))
    articles = json.loads((RAW_DIR / "summarization_corpus_20.json").read_text(encoding="utf-8"))

    # Compute corpus statistics for the NLP summarization dataset
    en_arts = [a for a in articles if a["language"] == "en"]
    hi_arts = [a for a in articles if a["language"] == "hi"]
    art_words = [len(tokenize(a["article"], lang=a["language"], keep_stopwords=True)) for a in articles]
    ref_words = [len(tokenize(a["reference_summary"], lang=a["language"], keep_stopwords=True)) for a in articles]
    art_sents = [len(split_sentences(a["article"])) for a in articles]

    inventory = {
        "aiml_user_churn.csv": {
            "rows": int(churn.shape[0]),
            "cols": int(churn.shape[1]),
            "null_total": int(churn.isna().sum().sum()),
            "duplicates": int(churn.duplicated().sum()),
            "churned_1": int((churn["churned"] == 1).sum()),
            "churned_0": int((churn["churned"] == 0).sum()),
            "churn_rate_pct": round(float(churn["churned"].mean() * 100), 1),
            "plan_counts": churn["plan_type"].value_counts().to_dict(),
            "gender_counts": churn["gender"].value_counts().to_dict(),
            "text_columns": 0,
        },
        "aiml_support_tickets.csv": {
            "rows": int(tickets.shape[0]),
            "cols": int(tickets.shape[1]),
            "null_total": int(tickets.isna().sum().sum()),
            "null_by_col": {k: int(v) for k, v in tickets.isna().sum().items() if v > 0},
            "unique_users": int(tickets["user_id"].nunique()),
            "category_counts": tickets["category"].value_counts().to_dict(),
            "resolved_counts": tickets["resolved"].value_counts().to_dict(),
            "text_columns": 0,
        },
        "aiml_tech_tests.json": {
            "rows": int(tech.shape[0]),
            "cols": int(tech.shape[1]),
            "null_total": int(tech.isna().sum().sum()),
            "null_by_col": {k: int(v) for k, v in tech.isna().sum().items() if v > 0},
            "pass_true": int(tech["pass"].sum()),
            "pass_false": int((~tech["pass"]).sum()),
            "pass_rate_pct": round(float(tech["pass"].mean() * 100), 1),
            "track_counts": tech["recommended_track"].fillna("none (failed)").value_counts().to_dict(),
            "text_columns": 0,
        },
        "summarization_corpus_20.json": {
            "rows": len(articles),
            "english_articles": len(en_arts),
            "hindi_articles": len(hi_arts),
            "null_total": 0,
            "avg_article_words": round(float(np.mean(art_words)), 1),
            "avg_reference_words": round(float(np.mean(ref_words)), 1),
            "avg_article_sentences": round(float(np.mean(art_sents)), 1),
            "text_columns": 2,
            "source_note": "Curated bilingual benchmark created for the Sarvam AI NLP brief (0 text columns in provided pack).",
        },
    }
    return churn, tickets, tech, articles, inventory


def run_leakage_audit_and_tabular_baselines(churn: pd.DataFrame, tickets: pd.DataFrame) -> dict:
    # 1. Explicit Leakage Audit
    churned_users = set(churn.loc[churn["churned"] == 1, "user_id"])
    retained_users = set(churn.loc[churn["churned"] == 0, "user_id"])
    ticket_users = set(tickets["user_id"])
    exact_match = (churned_users == ticket_users)
    retained_with_tickets = len(retained_users & ticket_users)

    # 2. Clean tabular tables (NO leaky ticket join in primary clean output!)
    t = tickets.copy()
    t["is_unresolved"] = (t["resolved"].str.lower() == "no").astype(int)
    sat_median = float(t["satisfaction_score"].median())
    t["satisfaction_score"] = t["satisfaction_score"].fillna(sat_median)
    t.to_csv(PROC_DIR / "support_tickets_cleaned.csv", index=False)

    df = churn.copy()
    df["plan_type_ord"] = df["plan_type"].map({"basic": 0, "premium": 1, "enterprise": 2}).astype(int)
    df["gender_F"] = (df["gender"] == "F").astype(int)
    df.to_csv(PROC_DIR / "churn_cleaned_leak_free.csv", index=False)

    # Also build the leaky merged matrix ONLY to quantify & report why it was rejected
    t_agg = t.groupby("user_id").agg(
        avg_resolution_hours=("resolution_time_hours", "mean"),
        unresolved_ticket_count=("is_unresolved", "sum"),
        avg_satisfaction=("satisfaction_score", "mean"),
    ).reset_index()
    df_leaky = df.merge(t_agg, on="user_id", how="left")
    df_leaky["avg_resolution_hours"] = df_leaky["avg_resolution_hours"].fillna(0.0)
    df_leaky["unresolved_ticket_count"] = df_leaky["unresolved_ticket_count"].fillna(0)
    df_leaky["avg_satisfaction"] = df_leaky["avg_satisfaction"].fillna(sat_median)

    y = df["churned"].copy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    # 3. Leakage Ablation across 4 feature regimes
    feature_regimes = [
        (
            "Dummy (Majority Class)",
            df[["age"]],
            DummyClassifier(strategy="most_frequent"),
            "Baseline floor (predicts churned=0 always)",
        ),
        (
            "Pre-Event Account Only [LR]",
            df[["age", "gender_F", "plan_type_ord", "monthly_charge"]],
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            "RECOMMENDED leak-free Week 1 baseline (no behavioral/ticket proxies)",
        ),
        (
            "Pre-Event Account Only [DT d=3]",
            df[["age", "gender_F", "plan_type_ord", "monthly_charge"]],
            DecisionTreeClassifier(max_depth=3, random_state=42),
            "RECOMMENDED leak-free tree baseline (no behavioral/ticket proxies)",
        ),
        (
            "Behavioral Proxies (no tickets) [LR]",
            df[["age", "gender_F", "plan_type_ord", "monthly_charge", "tenure_months", "login_frequency_monthly", "support_tickets_raised", "last_login_days_ago"]],
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            "High separability warning (r=+0.87 tickets, +0.83 last_login)",
        ),
        (
            "REJECTED: Ticket-Joined [LR]",
            df_leaky[["age", "gender_F", "plan_type_ord", "monthly_charge", "tenure_months", "login_frequency_monthly", "support_tickets_raised", "last_login_days_ago", "avg_resolution_hours", "unresolved_ticket_count", "avg_satisfaction"]],
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            "LEAKED: ticket presence == churned (16/16 exact identity)",
        ),
    ]

    ablation = []
    for label, X_reg, model, status in feature_regimes:
        acc_cv = cross_val_score(model, X_reg, y, cv=rskf, scoring="accuracy")
        f1_cv = cross_val_score(model, X_reg, y, cv=rskf, scoring="f1")
        auc_cv = (
            np.array([0.5]) if "Dummy" in label
            else cross_val_score(model, X_reg, y, cv=rskf, scoring="roc_auc")
        )
        ablation.append({
            "regime": label,
            "n_features": 0 if "Dummy" in label else int(X_reg.shape[1]),
            "cv_accuracy_mean": round(float(acc_cv.mean()), 4),
            "cv_accuracy_std": round(float(acc_cv.std()), 4),
            "cv_f1_mean": round(float(f1_cv.mean()), 4),
            "cv_auc_mean": round(float(auc_cv.mean()), 4),
            "status": status,
        })

    # 4. Also report a larger 70/30 stratified hold-out split (35 train / 15 test) on LEAK-FREE features
    safe_cols = ["age", "gender_F", "plan_type_ord", "monthly_charge"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[safe_cols], y, test_size=0.30, random_state=42, stratify=y
    )
    holdout = {}
    for mname, model in [
        ("Logistic Regression", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])),
        ("Decision Tree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]:
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1]
        holdout[mname] = {
            "train_size": int(len(y_tr)),
            "test_size": int(len(y_te)),
            "accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
            "confusion_matrix": confusion_matrix(y_te, preds).tolist(),
        }

    # Feature correlations with target
    corr_cols = ["age", "gender_F", "plan_type_ord", "monthly_charge", "tenure_months", "login_frequency_monthly", "last_login_days_ago", "support_tickets_raised"]
    corrs = {c: round(float(df[c].corr(y)), 3) for c in corr_cols}

    return {
        "leakage_audit": {
            "churned_users_count": len(churned_users),
            "ticket_users_count": len(ticket_users),
            "exact_1to1_identity": bool(exact_match),
            "retained_users_with_tickets": retained_with_tickets,
            "ticket_nulls_imputed_median": sat_median,
            "ticket_nulls_count": 4,
            "root_cause": (
                "Previous 100% hold-out accuracy was caused by (1) joining aiml_support_tickets.csv "
                "where all 16 ticketed users are the exact 16 churned users (0 retained users have tickets), "
                "plus (2) a tiny 10-row test split on near-linearly separable behavioral proxies. "
                "All ticket-join and behavioral proxy features are excluded from the revised primary baseline."
            ),
            "correlations_with_churned": corrs,
        },
        "ablation_50fold_cv": ablation,
        "leak_free_holdout_70_30": holdout,
        "safe_features": safe_cols,
    }


def run_nlp_lead3_baseline(articles: list[dict]) -> dict:
    """
    Week 1 PRIMARY NLP baseline for the Sarvam AI summarization brief:
    Lead-3 extractive baseline on the 20 curated English + Hindi articles.
    Week 2 upgrades this exact baseline into the FastAPI TF-IDF + MMR service.
    """
    rows = []
    for item in articles:
        t0 = time.perf_counter()
        sents = split_sentences(item["article"])
        summary = " ".join(sents[:3])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        rg = compute_rouge(summary, item["reference_summary"], lang=item["language"])
        rows.append({
            "article_id": item["id"],
            "language": item["language"],
            "input_sentences": len(sents),
            "summary_sentences": min(3, len(sents)),
            "latency_ms": latency_ms,
            "rouge1_f1": rg["rouge1_f1"],
            "rouge2_f1": rg["rouge2_f1"],
            "rougeL_f1": rg["rougeL_f1"],
            "ge_035": rg["rouge1_f1"] >= 0.35,
        })

    df_nlp = pd.DataFrame(rows)
    df_nlp.to_csv(METRICS_DIR / "week1_lead3_baseline.csv", index=False)

    def agg(sub: pd.DataFrame) -> dict:
        return {
            "count": int(len(sub)),
            "mean_rouge1_f1": round(float(sub["rouge1_f1"].mean()), 4),
            "mean_rouge2_f1": round(float(sub["rouge2_f1"].mean()), 4),
            "mean_rougeL_f1": round(float(sub["rougeL_f1"].mean()), 4),
            "mean_latency_ms": round(float(sub["latency_ms"].mean()), 3),
            "articles_ge_035": int(sub["ge_035"].sum()),
        }

    return {
        "method": "Lead-3 extractive baseline (first 3 sentences)",
        "overall": agg(df_nlp),
        "english": agg(df_nlp[df_nlp["language"] == "en"]),
        "hindi": agg(df_nlp[df_nlp["language"] == "hi"]),
        "note": "Exact same 20-article bilingual corpus carried forward into Week 2 FastAPI evaluation.",
    }


def make_charts(tab_res: dict, nlp_res: dict) -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Leakage Ablation + Leak-free Hold-out Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    ab = tab_res["ablation_50fold_cv"]
    labels = [
        "Dummy\n(majority)",
        "Leak-Free\nAccount [LR]",
        "Leak-Free\nAccount [DT]",
        "Behavior\nProxies [LR]",
        "REJECTED:\nTicket-Join",
    ]
    accs = [r["cv_accuracy_mean"] * 100 for r in ab]
    stds = [r["cv_accuracy_std"] * 100 for r in ab]
    colors = ["#94A3B8", "#0D9488", "#0F766E", "#F59E0B", "#E11D48"]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos, accs, xerr=stds, color=colors, height=0.58, capsize=3, error_kw={"ecolor": "#334155", "lw": 0.9})
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 114)
    axes[0].set_xlabel("Repeated 5-Fold CV Accuracy (%) — 10x5 = 50 folds")
    axes[0].set_title("Tabular Leakage Audit & Ablation (n=50)", fontweight="bold", color="#0F172A")
    axes[0].axvline(68.0, color="#64748B", linestyle=":", linewidth=1.0)
    for idx, val in enumerate(accs):
        axes[0].text(val + stds[idx] + 1.5, idx, f"{val:.1f}%", va="center", fontsize=7.5, fontweight="bold")

    # Right panel: Leak-free 70/30 Hold-out CM for LR (n=15)
    cm = np.array(tab_res["leak_free_holdout_70_30"]["Logistic Regression"]["confusion_matrix"])
    acc_h = tab_res["leak_free_holdout_70_30"]["Logistic Regression"]["accuracy"] * 100
    auc_h = tab_res["leak_free_holdout_70_30"]["Logistic Regression"]["roc_auc"]
    axes[1].imshow(cm, cmap="Teal" if False else "Blues", vmin=0, vmax=max(cm.max(), 1))
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred 0", "Pred 1"])
    axes[1].set_yticklabels(["True 0", "True 1"])
    axes[1].set_title(f"Leak-Free LR Hold-Out (n=15)\nAcc={acc_h:.1f}% | AUC={auc_h:.2f}", fontweight="bold", color="#0F172A")
    for r in range(2):
        for c in range(2):
            v = cm[r, c]
            axes[1].text(c, r, str(v), ha="center", va="center", fontsize=13, fontweight="bold", color="white" if v > cm.max() / 2 else "#0F172A")

    plt.tight_layout(pad=1.5)
    fig.savefig(CHARTS_DIR / "week1_leakage_audit.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Week 1 NLP Lead-3 Baseline ROUGE scores (sets up Week 2 directly!)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.75), dpi=180)
    fig.patch.set_facecolor("white")

    cats = ["English (n=10)", "Hindi (n=10)", "Overall (n=20)"]
    r1 = [nlp_res["english"]["mean_rouge1_f1"], nlp_res["hindi"]["mean_rouge1_f1"], nlp_res["overall"]["mean_rouge1_f1"]]
    r2 = [nlp_res["english"]["mean_rouge2_f1"], nlp_res["hindi"]["mean_rouge2_f1"], nlp_res["overall"]["mean_rouge2_f1"]]
    rl = [nlp_res["english"]["mean_rougeL_f1"], nlp_res["hindi"]["mean_rougeL_f1"], nlp_res["overall"]["mean_rougeL_f1"]]
    x = np.arange(3)
    axes[0].bar(x - 0.24, r1, width=0.24, color="#0D9488", label="ROUGE-1")
    axes[0].bar(x, rl, width=0.24, color="#2563EB", label="ROUGE-L")
    axes[0].bar(x + 0.24, r2, width=0.24, color="#64748B", label="ROUGE-2")
    axes[0].axhline(0.35, color="#DC2626", linestyle="--", linewidth=1.2, label="Target 0.35")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0, 0.56)
    axes[0].set_ylabel("F1 Score")
    axes[0].set_title("Week 1 Lead-3 Baseline (20 Bilingual Articles)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    for idx, val in enumerate(r1):
        axes[0].text(idx - 0.24, val + 0.015, f"{val:.3f}", ha="center", fontsize=7)

    pass_counts = [nlp_res["english"]["articles_ge_035"], nlp_res["hindi"]["articles_ge_035"], nlp_res["overall"]["articles_ge_035"]]
    totals = [10, 10, 20]
    pct = [p / t * 100 for p, t in zip(pass_counts, totals)]
    axes[1].bar(cats, pct, color=["#0D9488", "#2563EB", "#0F766E"], width=0.52)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("% Articles >= 0.35 ROUGE-1")
    axes[1].set_title("Articles Meeting ROUGE-1 >= 0.35 (Lead-3)", fontweight="bold")
    for idx, (p, t, pc) in enumerate(zip(pass_counts, totals, pct)):
        axes[1].text(idx, pc + 2.5, f"{p}/{t} ({pc:.0f}%)", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout(pad=1.5)
    fig.savefig(CHARTS_DIR / "week1_nlp_lead3_baseline.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_dirs()
    churn, tickets, tech, articles, inventory = load_and_inventory()
    tab_res = run_leakage_audit_and_tabular_baselines(churn, tickets)
    nlp_res = run_nlp_lead3_baseline(articles)
    make_charts(tab_res, nlp_res)

    summary = {
        "inventory": inventory,
        "tabular_leakage_and_baselines": tab_res,
        "nlp_lead3_baseline": nlp_res,
    }
    (METRICS_DIR / "week1_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== WEEK 1 REVISED PIPELINE COMPLETE ===")
    print("Leakage audit exact_1to1_identity:", tab_res["leakage_audit"]["exact_1to1_identity"])
    print("Ablation:", json.dumps(tab_res["ablation_50fold_cv"], indent=2))
    print("Leak-free 70/30 Hold-out:", json.dumps(tab_res["leak_free_holdout_70_30"], indent=2))
    print("Week 1 Lead-3 NLP Baseline:", json.dumps(nlp_res["overall"], indent=2))


if __name__ == "__main__":
    main()
