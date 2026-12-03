"""Accuracy at each SOC level, top-k recall, calibration and risk-controlled abstention."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import beta

from occucode.onet import LEVELS


def correct_at(pred: str | None, gold: Sequence[str], level: str = "onet") -> bool:
    if not isinstance(pred, str) or not pred:  # None, or NaN after a round trip through parquet
        return False
    f = LEVELS[level]
    return f(pred) in {f(g) for g in gold}


def accuracy_table(preds: Sequence[str | None], golds: Sequence[Sequence[str]]) -> dict[str, float]:
    return {lvl: float(np.mean([correct_at(p, g, lvl) for p, g in zip(preds, golds, strict=True)]))
            for lvl in LEVELS}


def recall_at_k(ranked: Sequence[Sequence[str]], golds: Sequence[Sequence[str]], k: int) -> float:
    return float(np.mean([bool(set(r[:k]) & set(g)) for r, g in zip(ranked, golds, strict=True)]))


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better): mean error as we accept more items."""
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    err = 1.0 - np.asarray(correct, float)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    return 1.0 if n == 0 else float(beta.ppf(1 - delta, k + 1, n - k)) if k < n else 1.0


def risk_control_threshold(conf: np.ndarray, correct: np.ndarray, alpha: float = 0.05,
                           delta: float = 0.1) -> float:
    """Lowest confidence threshold whose accepted set has error <= alpha, with probability 1 - delta.

    Candidate thresholds are the confidence quantiles that accept 5%, 10%, ..., 100% of items. They are
    tested from the highest down and testing stops at the first failure (fixed-sequence testing), so the
    guarantee holds without a multiple-testing correction. Returns inf if none passes.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    grid = np.unique(np.quantile(conf, 1 - np.arange(0.05, 1.0001, 0.05), method="higher"))
    best = np.inf
    for t in grid[::-1]:
        acc = conf >= t
        n, k = int(acc.sum()), int((~correct[acc]).sum())
        if clopper_pearson_upper(k, n, delta) <= alpha:
            best = float(t)
        else:
            break
    return best


def selective(conf: np.ndarray, correct: np.ndarray, t: float) -> dict[str, float]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    acc = conf >= t
    return {"coverage": float(acc.mean()),
            "accepted_error": float(1 - correct[acc].mean()) if acc.any() else float("nan"),
            "n_accepted": int(acc.sum())}
