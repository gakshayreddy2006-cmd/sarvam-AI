"""
Self-contained bilingual (English + Hindi) text preprocessing and ROUGE utilities
for Week 1 standalone reproducibility (zero external sibling folder dependencies).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import List, Tuple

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

HI_STOPWORDS = {
    "का", "की", "के", "को", "में", "से", "पर", "ने", "है", "हैं", "था", "थी",
    "थे", "और", "या", "एक", "यह", "वह", "ये", "वे", "इस", "उस", "भी", "तो",
    "ही", "कि", "जो", "कर", "करना", "किया", "गया", "गई", "गए", "होता", "होती",
    "होते", "हुआ", "हुई", "हुए", "रहा", "रही", "रहे", "लिए", "साथ", "बाद", "तक",
    "द्वारा", "अपनी", "अपने", "अपना", "अब", "जब", "तब", "अगर", "लेकिन", "परंतु",
    "क्योंकि", "तथा", "एवं", "नहीं", "सकता", "सकती", "सकते", "जा", "जाता", "जाती",
    "जाते", "दे", "दिया", "दी", "ले", "लिया", "ली", "हो", "करते", "करती", "करता",
}

_ABBR_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|Rs)\.", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")
_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def tokenize(text: str, lang: str = "en", keep_stopwords: bool = False) -> List[str]:
    norm = unicodedata.normalize("NFC", text)
    raw = _TOKEN_RE.findall(norm)
    tokens = [t.lower() if lang == "en" else t for t in raw]
    if keep_stopwords:
        return tokens
    stopwords = HI_STOPWORDS if lang == "hi" else EN_STOPWORDS
    return [t for t in tokens if t not in stopwords and len(t) > 1]


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    protected = _ABBR_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts = _SENT_SPLIT_RE.split(protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return [s for s in sentences if len(tokenize(s, keep_stopwords=True)) >= 2]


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
    p = overlap / pred_total
    r = overlap / ref_total
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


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
    pred_toks = tokenize(prediction, lang=lang, keep_stopwords=True)
    ref_toks = tokenize(reference, lang=lang, keep_stopwords=True)
    r1_p, r1_r, r1_f = _rouge_n_f1(pred_toks, ref_toks, 1)
    _, _, r2_f = _rouge_n_f1(pred_toks, ref_toks, 2)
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
