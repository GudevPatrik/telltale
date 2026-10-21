"""Evaluation metrics, including the signal-detection measures used in the
deception literature (A' sensitivity, B'' response bias), so TELLTALE can be
compared directly with human-observer studies such as Zloteanu & Richardson.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score


def a_prime(hit: float, fa: float) -> float:
    """Non-parametric sensitivity (Grier, 1971). 0.5 = chance, 1.0 = perfect."""
    if hit == fa:
        return 0.5
    if hit > fa:
        return 0.5 + ((hit - fa) * (1 + hit - fa)) / (4 * hit * (1 - fa) + 1e-12)
    return 0.5 - ((fa - hit) * (1 + fa - hit)) / (4 * fa * (1 - hit) + 1e-12)


def b_double_prime(hit: float, fa: float) -> float:
    """Response bias (Grier). <0 = 'lie' bias, >0 = 'truth' bias."""
    num = hit * (1 - hit) - fa * (1 - fa)
    den = hit * (1 - hit) + fa * (1 - fa)
    if den == 0:
        return 0.0
    return float(num / den) if hit >= fa else float(-num / den)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def evaluate(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = (p >= threshold).astype(int)
    hit = float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))  # lies flagged
    fa = float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1))  # truths flagged
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "truth_accuracy": 1 - fa,
        "lie_accuracy": hit,
        "a_prime": a_prime(hit, fa),
        "b_double_prime": b_double_prime(hit, fa),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(p, y),
    }


def group_gap(p: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Fairness audit: false-positive rate per group and the max gap."""
    fpr = {}
    for g in np.unique(groups):
        m = (groups == g) & (y == 0)
        if m.sum() >= 10:
            fpr[str(g)] = float((p[m] >= 0.5).mean())
    gap = max(fpr.values()) - min(fpr.values()) if len(fpr) > 1 else 0.0
    return {"fpr_by_group": fpr, "max_fpr_gap": gap}
