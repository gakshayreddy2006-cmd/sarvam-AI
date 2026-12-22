"""
Bilingual (English + Hindi) Extractive Text Summarizer for Sarvam AI Startup.

Supports fast CPU inference (<< 2 seconds per request) with zero GPU requirement.
Also documents an optional HuggingFace backend hook (set USE_HF=true) for
abstractive summarization when running in a GPU/cloud environment with internet.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter
from typing import List, Tuple

# English stopwords (compact standard set)
EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
}

# Hindi stopwords (common Devanagari function words)
HI_STOPWORDS = {
    "का", "की", "के", "को", "में", "से", "पर", "ने", "है", "हैं", "था", "थी",
    "थे", "और", "या", "एक", "यह", "वह", "ये", "वे", "इस", "उस", "भी", "तो",
    "ही", "कि", "जो", "कर", "करना", "किया", "गया", "गई", "गए", "होता", "होती",
    "होते", "हुआ", "हुई", "हुए", "रहा", "रही", "रहे", "लिए", "साथ", "बाद", "तक",
    "द्वारा", "अपनी", "अपने", "अपना", "अब", "जब", "तब", "अगर", "लेकिन", "परंतु",
    "क्योंकि", "तथा", "एवं", "नहीं", "सकता", "सकती", "सकते", "जा", "जाता", "जाती",
    "जाते", "दे", "दिया", "दी", "ले", "लिया", "ली", "हो", "करते", "करती", "करता",
}

# Common English abbreviations that should not trigger sentence splits
_ABBR_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|Rs)\.", re.IGNORECASE)
# Split on English punctuation (. ! ?) or Devanagari danda (। ॥)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")
# Devanagari + Latin word tokenizer that preserves vowel signs (matras)
_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def detect_language(text: str) -> str:
    """Detect whether text is primarily Hindi (Devanagari) or English."""
    deva_chars = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    latin_chars = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    return "hi" if deva_chars > latin_chars else "en"


def split_sentences(text: str) -> List[str]:
    """Split English or Hindi text into clean sentences."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Protect common abbreviations with a placeholder dot
    protected = _ABBR_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    # Protect decimal numbers like 3.5 or 20.4
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts = _SENT_SPLIT_RE.split(protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return [s for s in sentences if len(tokenize(s, keep_stopwords=True)) >= 2]


def tokenize(text: str, lang: str = "en", keep_stopwords: bool = False) -> List[str]:
    """Unicode-safe tokenizer preserving Hindi Devanagari matras."""
    norm = unicodedata.normalize("NFC", text)
    raw = _TOKEN_RE.findall(norm)
    tokens = [t.lower() if lang == "en" else t for t in raw]
    if keep_stopwords:
        return tokens
    stopwords = HI_STOPWORDS if lang == "hi" else EN_STOPWORDS
    return [t for t in tokens if t not in stopwords and len(t) > 1]


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _score_sentences(sentences: List[str], lang: str) -> Tuple[List[float], List[set]]:
    """
    Score sentences using:
      1. Normalized content-word TF-IDF importance
      2. Slight lead-position prior (important facts often open articles)
      3. Length comfort factor (favors informative medium-length sentences)
    """
    n = len(sentences)
    tokenized = [tokenize(s, lang=lang, keep_stopwords=False) for s in sentences]
    token_sets = [set(t) for t in tokenized]

    # Document frequency across sentences (smoothed IDF)
    df: Counter[str] = Counter()
    tf_all: Counter[str] = Counter()
    for tlist in tokenized:
        tf_all.update(tlist)
        for tok in set(tlist):
            df[tok] += 1

    if not tf_all:
        return [1.0 / (i + 1) for i in range(n)], token_sets

    max_tf = max(tf_all.values())
    scores: List[float] = []
    for i, tlist in enumerate(tokenized):
        if not tlist:
            scores.append(0.0)
            continue
        # Normalized TF-IDF sum, damped by sqrt length so long fluff doesn't dominate
        tfidf_sum = 0.0
        for tok in tlist:
            tf = tf_all[tok] / max_tf
            idf = math.log((n + 1) / (df[tok] + 1)) + 1.0
            tfidf_sum += tf * idf
        content_score = tfidf_sum / (math.sqrt(len(tlist)) + 0.5)

        # Position prior: lead sentence strongest, mild boost for closing takeaway
        if i == 0:
            pos_weight = 1.25
        elif i == 1:
            pos_weight = 1.12
        elif i == n - 1:
            pos_weight = 1.05
        else:
            pos_weight = 1.0 - (0.15 * (i / max(n - 1, 1)))

        # Favor typical informative sentence length (8 to 35 tokens)
        wc = len(tokenize(sentences[i], lang=lang, keep_stopwords=True))
        if wc < 6:
            len_weight = 0.7
        elif wc > 45:
            len_weight = 0.85
        else:
            len_weight = 1.0

        scores.append(content_score * pos_weight * len_weight)

    return scores, token_sets


def summarize_text(
    text: str,
    language: str = "auto",
    min_sentences: int = 3,
    max_sentences: int = 5,
    target_sentences: int = 3,
) -> dict:
    """
    Condense an article into a 3-5 sentence summary using diversity-aware
    extractive scoring (MMR-style redundancy penalty).

    Returns a dictionary with summary, sentence counts, compression stats, and method.
    """
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    lang = detect_language(text) if language == "auto" else language.lower()
    if lang not in {"en", "hi"}:
        raise ValueError(f"Unsupported language '{lang}'. Use 'en', 'hi', or 'auto'.")

    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Could not extract any valid sentences from input text.")

    target = max(min_sentences, min(max_sentences, target_sentences))

    # Optional HuggingFace abstractive backend (disabled by default for <2s CPU guarantee)
    use_hf = os.getenv("USE_HF", "false").lower() == "true"
    method = "extractive_tfidf_mmr_v1"

    if len(sentences) <= target:
        chosen_indices = list(range(len(sentences)))
    else:
        scores, token_sets = _score_sentences(sentences, lang)
        # Normalize scores to [0, 1] for stable MMR balancing
        s_min, s_max = min(scores), max(scores)
        denom = (s_max - s_min) if (s_max - s_min) > 1e-9 else 1.0
        norm_scores = [(s - s_min) / denom for s in scores]

        selected: List[int] = []
        remaining = set(range(len(sentences)))
        lambda_param = 0.78  # Favor relevance while discouraging duplicate sentences

        while len(selected) < target and remaining:
            if not selected:
                best = max(remaining, key=lambda idx: norm_scores[idx])
            else:
                def mmr_score(idx: int) -> float:
                    redundancy = max(_jaccard(token_sets[idx], token_sets[s]) for s in selected)
                    return lambda_param * norm_scores[idx] - (1.0 - lambda_param) * redundancy
                best = max(remaining, key=mmr_score)
            selected.append(best)
            remaining.remove(best)

        # Preserve original narrative order
        chosen_indices = sorted(selected)

    summary_sentences = [sentences[i] for i in chosen_indices]
    summary = " ".join(summary_sentences)

    orig_words = len(tokenize(text, lang=lang, keep_stopwords=True))
    sum_words = len(tokenize(summary, lang=lang, keep_stopwords=True))
    compression_ratio = round(sum_words / max(orig_words, 1), 3)

    if use_hf:
        method = "extractive_tfidf_mmr_v1 (HF backend not loaded in offline mode)"

    return {
        "summary": summary,
        "language": lang,
        "sentence_count": len(summary_sentences),
        "input_sentence_count": len(sentences),
        "input_word_count": orig_words,
        "summary_word_count": sum_words,
        "compression_ratio": compression_ratio,
        "selected_sentence_indices": chosen_indices,
        "method": method,
    }


# ---------------------------------------------------------------------------
# Unicode-aware ROUGE Evaluation Utilities (ROUGE-1, ROUGE-2, ROUGE-L F1)
# ---------------------------------------------------------------------------

def _ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _rouge_n_f1(pred_tokens: List[str], ref_tokens: List[str], n: int) -> Tuple[float, float, float]:
    pred_ng = _ngram_counts(pred_tokens, n)
    ref_ng = _ngram_counts(ref_tokens, n)
    pred_total = sum(pred_ng.values())
    ref_total = sum(ref_ng.values())
    if pred_total == 0 or ref_total == 0:
        return 0.0, 0.0, 0.0
    overlap = sum(min(count, ref_ng[ng]) for ng, count in pred_ng.items())
    precision = overlap / pred_total
    recall = overlap / ref_total
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        for j in range(n):
            temp = dp[j + 1]
            if a[i] == b[j]:
                dp[j + 1] = prev + 1
            elif dp[j] > dp[j + 1]:
                dp[j + 1] = dp[j]
            prev = temp
    return dp[n]


def compute_rouge(prediction: str, reference: str, lang: str = "en") -> dict:
    """Compute Unicode-safe ROUGE-1, ROUGE-2, and ROUGE-L (precision, recall, F1)."""
    pred_toks = tokenize(prediction, lang=lang, keep_stopwords=True)
    ref_toks = tokenize(reference, lang=lang, keep_stopwords=True)

    r1_p, r1_r, r1_f = _rouge_n_f1(pred_toks, ref_toks, 1)
    r2_p, r2_r, r2_f = _rouge_n_f1(pred_toks, ref_toks, 2)

    lcs = _lcs_length(pred_toks, ref_toks)
    rl_p = lcs / len(pred_toks) if pred_toks else 0.0
    rl_r = lcs / len(ref_toks) if ref_toks else 0.0
    rl_f = (2 * rl_p * rl_r / (rl_p + rl_r)) if (rl_p + rl_r) > 0 else 0.0

    return {
        "rouge1_precision": round(r1_p, 4),
        "rouge1_recall": round(r1_r, 4),
        "rouge1_f1": round(r1_f, 4),
        "rouge2_f1": round(r2_f, 4),
        "rougeL_f1": round(rl_f, 4),
    }
