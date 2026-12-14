import json

import optuna
import pytest

from creditrisk.config import TARGET_COLUMN, TuningConfig
from creditrisk.models.tuning import (
    SEARCH_SPACES,
    load_best_params,
    make_objective,
    run_tuning,
    tune,
)
from creditrisk.models.zoo import build_model


@pytest.fixture
def xy(clean_frame):
    return clean_frame.drop(columns=TARGET_COLUMN), clean_frame[TARGET_COLUMN]


@pytest.mark.parametrize("model", sorted(SEARCH_SPACES))
def test_search_space_params_are_accepted_by_model(xy, model):
    _, y = xy
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    params = SEARCH_SPACES[model](study.ask())
    # build_model rejects unknown parameter names, so this checks the space.
    build_model(model, "none", y.to_numpy(), params=params)


@pytest.mark.parametrize("metric", ["log_loss", "roc_auc"])
def test_tune_returns_best_trial(xy, metric):
    X, y = xy
    cfg = TuningConfig(n_trials=3, cv_folds=3, timeout_seconds=60, metric=metric)
    result, study = tune("logreg", X, y, cfg, seed=0, n_jobs=1)
    assert result.n_trials == 3
    assert result.best_params == study.best_params
    values = [t.value for t in study.trials if t.value is not None]
    best = min(values) if metric == "log_loss" else max(values)
    assert result.best_value == pytest.approx(best)


def test_objective_records_fold_scores(xy):
    X, y = xy
    cfg = TuningConfig(n_trials=1, cv_folds=3, metric="roc_auc")
    study = optuna.create_study(direction="maximize")
    study.optimize(make_objective("logreg", X, y, cfg, seed=0, n_jobs=1), n_trials=1)
    assert len(study.trials[0].user_attrs["fold_scores"]) == 3


def test_unknown_model_or_metric(xy):
    X, y = xy
    with pytest.raises(KeyError):
        make_objective("random_forest", X, y, TuningConfig(), seed=0)
    with pytest.raises(ValueError):
        TuningConfig(metric="accuracy")


def test_run_tuning_persists_results(project_cfg, tmp_path):
    result = run_tuning(project_cfg, "logreg", n_jobs=1)
    best = tmp_path / "reports" / "tuning" / "logreg_best.json"
    assert json.loads(best.read_text())["model"] == "logreg"
    assert load_best_params(best) == result.best_params
    assert (tmp_path / "reports" / "tuning" / "logreg_trials.csv").exists()
