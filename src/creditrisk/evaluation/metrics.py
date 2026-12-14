"""Probability and business-cost metrics.

Costs are reported per client, so numbers are comparable across splits of
different sizes. ``cost_ratio`` divides by the cost of the trivial policy
"approve everyone" (every default is missed), which is the baseline a
scorecard has to beat to be worth deploying: a ratio of 0.6 means the model
avoids 40% of the losses of doing nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from creditrisk.config import CostConfig


def _as_arrays(y_true: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(proba, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"y_true and proba differ in length: {y.shape} vs {p.shape}")
    if y.size == 0:
        raise ValueError("cannot score an empty prediction set")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y_true must be binary 0/1")
    return y, p


def expected_cost(y_true: np.ndarray, proba: np.ndarray, threshold: float, cost: CostConfig) -> float:
    """Average misclassification cost per client when flagging ``proba >= threshold``."""
    y, p = _as_arrays(y_true, proba)
    flagged = p >= threshold
    fn = np.sum(~flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    return float((cost.false_negative * fn + cost.false_positive * fp) / y.size)


def approve_all_cost(y_true: np.ndarray, cost: CostConfig) -> float:
    """Per-client cost of flagging nobody: every default becomes a false negative."""
    y = np.asarray(y_true).astype(int).ravel()
    return float(cost.false_negative * y.mean())


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    cost: float


def min_cost_threshold(y_true: np.ndarray, proba: np.ndarray, cost: CostConfig) -> ThresholdChoice:
    """Find the threshold that minimises :func:`expected_cost` on ``(y_true, proba)``.

    Sweeps every distinct score in one pass: after sorting scores in
    descending order, flagging the top ``k`` clients gives
    ``FP_k = cumsum(1 - y)`` and ``FN_k = n_pos - cumsum(y)``. Ties are
    handled by only evaluating cut points between distinct scores, since a
    threshold cannot separate two equal probabilities. Flagging nobody is
    included as a candidate (threshold just above the max score).

    The returned threshold is optimistic on the data it was chosen on; select
    it on validation data and report the cost on held-out data.
    """
    y, p = _as_arrays(y_true, proba)
    order = np.argsort(-p, kind="mergesort")
    p_sorted, y_sorted = p[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    fn = y.sum() - tp

    # Last index of each run of equal scores = valid cut points.
    last_of_run = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    costs = (cost.false_negative * fn + cost.false_positive * fp)[last_of_run] / y.size
    thresholds = p_sorted[last_of_run]

    nobody = cost.false_negative * y.sum() / y.size
    best = int(np.argmin(costs))
    if nobody <= costs[best]:
        return ThresholdChoice(threshold=float(np.nextafter(p.max(), np.inf)), cost=float(nobody))
    return ThresholdChoice(threshold=float(thresholds[best]), cost=float(costs[best]))


def probability_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Ranking (ROC-AUC, PR-AUC) and calibration-sensitive (Brier, log loss) metrics."""
    y, p = _as_arrays(y_true, proba)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
    }
