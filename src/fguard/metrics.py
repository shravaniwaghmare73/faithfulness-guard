"""Detection metrics, thresholds chosen on calibration data, and a recall guarantee.

Thresholds are never tuned on the test set: the F1 threshold and the conformal threshold both
come from a separate calibration sample (drawn from RAGTruth's training split).

Recall guarantee (split conformal): with n hallucinated calibration sentences whose scores
are s_1 <= ... <= s_n, flagging every sentence scoring at least s_k, k = floor(alpha (n + 1)),
misses a new hallucinated sentence with probability at most alpha, provided calibration and
test sentences are exchangeable. The price is the false-alarm rate on supported sentences,
reported alongside.
"""

from __future__ import annotations

import math

import numpy as np


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def auprc(y, s) -> float:
    from sklearn.metrics import average_precision_score

    y = np.asarray(y)
    return float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")


def prf(y, flagged) -> dict:
    y, f = np.asarray(y, bool), np.asarray(flagged, bool)
    tp, fp, fn = int((y & f).sum()), int((~y & f).sum()), int((y & ~f).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "flag_rate": round(float(f.mean()), 4) if len(f) else 0.0}  # fmt: skip


def best_f1_threshold(y, s) -> float:
    """Threshold maximising F1 on calibration data (flag when score >= threshold)."""
    y, s = np.asarray(y), np.asarray(s, float)
    best_t, best_f = 0.5, -1.0
    for t in np.unique(s):
        f = prf(y, s >= t)["f1"]
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def conformal_recall_threshold(scores_of_positives, alpha: float) -> float:
    s = np.sort(np.asarray(scores_of_positives, float))
    k = math.floor(alpha * (len(s) + 1))
    return float(s[k - 1]) if k >= 1 else float("-inf")


def bootstrap_auroc(y, s, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(auroc(y[i], s[i]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))
