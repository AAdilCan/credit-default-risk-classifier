import numpy as np
import pytest

from creditrisk.config import CostConfig
from creditrisk.evaluation.metrics import (
    approve_all_cost,
    expected_cost,
    min_cost_threshold,
    probability_metrics,
)

COST = CostConfig(false_negative=5.0, false_positive=1.0)


def brute_force_min_cost(y, p, cost):
    candidates = np.r_[np.unique(p), np.nextafter(p.max(), np.inf)]
    return min(expected_cost(y, p, t, cost) for t in candidates)


def test_expected_cost_counts_errors():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    # One FN (cost 5) and one FP (cost 1) over 4 clients.
    assert expected_cost(y, p, 0.5, COST) == pytest.approx(6 / 4)


def test_threshold_is_inclusive():
    y = np.array([1, 0])
    p = np.array([0.5, 0.2])
    assert expected_cost(y, p, 0.5, COST) == 0.0


def test_approve_all_cost():
    assert approve_all_cost(np.array([1, 0, 0, 0]), COST) == pytest.approx(5 / 4)


@pytest.mark.parametrize("seed", range(5))
def test_min_cost_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 200)
    # Rounded scores force plenty of ties.
    p = np.round(np.clip(0.3 * y + rng.uniform(0, 0.7, 200), 0, 1), 2)
    choice = min_cost_threshold(y, p, COST)
    assert choice.cost == pytest.approx(brute_force_min_cost(y, p, COST))
    assert expected_cost(y, p, choice.threshold, COST) == pytest.approx(choice.cost)


def test_min_cost_can_flag_nobody():
    # With very expensive false alarms the best policy is to approve everyone.
    cost = CostConfig(false_negative=1.0, false_positive=100.0)
    y = np.array([0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    choice = min_cost_threshold(y, p, cost)
    assert choice.threshold > p.max()
    assert choice.cost == pytest.approx(approve_all_cost(y, cost))


def test_perfect_ranking_has_zero_tuned_cost():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.9])
    assert min_cost_threshold(y, p, COST).cost == 0.0


def test_probability_metrics_perfect_and_bounds():
    y = np.array([0, 1, 0, 1])
    m = probability_metrics(y, np.array([0.0, 1.0, 0.0, 1.0]))
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert m["brier"] == 0.0
    assert np.isfinite(m["log_loss"])


@pytest.mark.parametrize(
    "y, p",
    [
        (np.array([0, 1]), np.array([0.5])),
        (np.array([], dtype=int), np.array([])),
        (np.array([0, 2]), np.array([0.1, 0.9])),
    ],
)
def test_rejects_bad_inputs(y, p):
    with pytest.raises(ValueError):
        expected_cost(y, p, 0.5, COST)
