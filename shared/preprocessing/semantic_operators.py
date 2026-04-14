"""
Semantic similarity operators for sequence-aware item selection.

Replaces random.choice() with semantically-informed picks using
a combined Jaccard + Pearson similarity measure.
"""

import numpy as np


def jaccard(a, b):
    """Jaccard similarity between two sequences (treats them as sets)."""
    set_a, set_b = set(a), set(b)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def pearson(a, b):
    """Pearson correlation between two equal-length numeric sequences."""
    if len(a) > 1 and len(b) > 1:
        min_len = min(len(a), len(b))
        return float(np.corrcoef(a[:min_len], b[:min_len])[0, 1])
    return 0.0


def semantic_similarity(a, b):
    """
    Combined similarity: 50% Jaccard (lexical overlap) + 50% Pearson (numeric correlation).

    Works on any sequence — string tokens, integers, URLs, etc.
    Numeric correlation is computed on the raw index positions when items
    are not directly numeric.
    """
    j = jaccard(a, b)
    # Convert to numeric indices for Pearson if needed
    try:
        a_num = [float(x) for x in a]
        b_num = [float(x) for x in b]
    except (TypeError, ValueError):
        a_num = list(range(len(a)))
        b_num = list(range(len(b)))
    p = pearson(a_num, b_num)
    # Pearson can be NaN if std-dev is 0 — treat as 0
    if np.isnan(p):
        p = 0.0
    return 0.5 * j + 0.5 * p


def pick_semantic_item(seq, candidates):
    """
    Select the most semantically similar candidate to the reference sequence.

    Args:
        seq:        Reference sequence (list of tokens/values).
        candidates: Iterable of candidate sequences to compare against.

    Returns:
        The candidate sequence with the highest semantic_similarity to seq.
    """
    scores = [(c, semantic_similarity(seq, c)) for c in candidates]
    return max(scores, key=lambda x: x[1])[0]
