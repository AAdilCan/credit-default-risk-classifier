import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from creditrisk.config import TARGET_COLUMN, CostConfig
from creditrisk.models.compare import (
    cross_validate_config,
    paired_auc_delta,
    plot_comparison,
    run_comparison,
    summarise,
    to_markdown,
)

COST = CostConfig()


@pytest.fixture
def xy(clean_frame):
    return clean_frame.drop(columns=TARGET_COLUMN), clean_frame[TARGET_COLUMN]


def test_oof_covers_every_row(xy):
    X, y = xy
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    result = cross_validate_config("logreg", "none", X, y, cv, COST, seed=0, n_jobs=1)
    assert len(result.folds) == 3
    assert result.oof_proba.shape == (len(y),)
    assert not np.isnan(result.oof_proba).any()
    assert [f.fold for f in result.folds] == [0, 1, 2]


def test_comparison_summary_shape_and_outputs(xy, tmp_path):
    X, y = xy
    folds, oof = run_comparison(
        X, y, COST, ["logreg", "lightgbm"], ["none", "class_weight"], n_folds=3, seed=0, n_jobs=1
    )
    assert len(folds) == 2 * 2 * 3
    assert set(oof) == {(m, s) for m in ("logreg", "lightgbm") for s in ("none", "class_weight")}

    summary = summarise(folds, oof, y, COST)
    assert len(summary) == 4
    assert summary["roc_auc_mean"].is_monotonic_decreasing
    # The tuned cost is a minimum over thresholds, so it cannot exceed approve-all.
    assert (summary["cost_ratio_tuned"] <= 1.0 + 1e-12).all()

    md = to_markdown(summary)
    assert md.count("\n") == 2 + 4
    assert "n/a" not in md
    plot_comparison(summary, tmp_path / "cmp.png")
    assert (tmp_path / "cmp.png").stat().st_size > 0


def test_folds_are_paired_across_configs(xy):
    """Every configuration must see the same fold assignment."""
    X, y = xy
    _, oof = run_comparison(X, y, COST, ["logreg"], ["none", "class_weight"], 3, seed=0, n_jobs=1)
    a, b = oof[("logreg", "none")], oof[("logreg", "class_weight")]
    # Class weighting shifts probabilities up but should barely change ranking.
    assert pd.Series(a).corr(pd.Series(b), method="spearman") > 0.95
    assert b.mean() > a.mean()


def test_paired_delta_is_zero_for_reference_and_matches_manual():
    folds = pd.DataFrame({
        "model": ["m"] * 4,
        "strategy": ["none", "none", "smote", "smote"],
        "fold": [0, 1, 0, 1],
        "roc_auc": [0.70, 0.80, 0.68, 0.79],
    })
    delta = paired_auc_delta(folds)
    assert delta.loc[("m", "none"), "auc_delta_mean"] == 0.0
    assert delta.loc[("m", "smote"), "auc_delta_mean"] == pytest.approx(-0.015)


def test_paired_delta_without_reference_is_nan():
    folds = pd.DataFrame({"model": ["m"], "strategy": ["smote"], "fold": [0], "roc_auc": [0.7]})
    assert paired_auc_delta(folds)["auc_delta_mean"].isna().all()
