"""Deterministic retrieval and answer-quality evaluation metrics."""

import re
import string
from collections import Counter

ARTICLES = {"a", "an", "the"}


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, remove English articles, and collapse whitespace."""
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    tokens = [tok for tok in no_punct.split() if tok not in ARTICLES]
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


# --- Retrieval Metrics ---


def hit_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Return 1.0 if at least one relevant document appears in the top-k results, else 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant_set for doc_id in top_k) else 0.0


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Return 1 / rank of the first relevant retrieved document (0.0 if none found)."""
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return round(1.0 / rank, 4)
    return 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Return fraction of unique relevant documents retrieved within top-k."""
    if not relevant_ids or k <= 0:
        return 0.0
    relevant_set = set(relevant_ids)
    retrieved_top_k = set(retrieved_ids[:k])
    return round(len(relevant_set & retrieved_top_k) / len(relevant_set), 4)


# --- Answer Quality Metrics ---


def exact_match(predicted: str, expected: str) -> float:
    """Normalized exact-match check (1.0 or 0.0)."""
    norm_pred = normalize_text(predicted)
    norm_exp = normalize_text(expected)
    if not norm_exp:
        return 0.0
    return 1.0 if norm_pred == norm_exp else 0.0


def token_f1(predicted: str, expected: str) -> float:
    """SQuAD-style token-level F1 overlap between predicted and expected answers."""
    pred_tokens = tokenize(predicted)
    exp_tokens = tokenize(expected)
    if not pred_tokens and not exp_tokens:
        return 1.0
    if not pred_tokens or not exp_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(exp_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(exp_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def rubric_score(
    predicted: str,
    expected: str,
    required_keywords: list[str] | None = None,
    forbidden_keywords: list[str] | None = None,
) -> float:
    """Deterministic keyword rubric check in [0.0, 1.0].

    - Checks fraction of `required_keywords` (case-insensitive substring match) present.
      If `required_keywords` is empty, falls back to `token_f1(predicted, expected)`.
    - Applies a penalty for any `forbidden_keywords` (hallucination / contradiction triggers) found.
    """
    pred_lower = predicted.lower()
    required = [kw.strip().lower() for kw in (required_keywords or []) if kw.strip()]
    forbidden = [kw.strip().lower() for kw in (forbidden_keywords or []) if kw.strip()]

    if required:
        hits = sum(1 for kw in required if kw in pred_lower)
        base_score = hits / len(required)
    else:
        base_score = token_f1(predicted, expected)

    if forbidden:
        violations = sum(1 for kw in forbidden if kw in pred_lower)
        penalty = violations / len(forbidden)
        base_score = max(0.0, base_score - penalty)

    return round(base_score, 4)
