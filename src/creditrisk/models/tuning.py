"""Optuna hyperparameter search for the gradient-boosted models.

Objective: mean cross-validated **log loss** on the train split by default.
I chose a proper scoring rule over ROC-AUC because the probabilities feed a
cost-based decision later. AUC can't tell a well-scaled model from one that
ranks the same but says 0.9 when it means 0.3, and it is also flat across a
lot of the search space here, which gives TPE little to work with. ROC-AUC
is still available through ``tuning.metric`` for comparison.

Each trial reports its running mean after every fold, so the median pruner
can stop clearly bad trials after one or two folds instead of all five.

    python -m creditrisk.models.tuning --model lightgbm
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from creditrisk.config import Config, TuningConfig
from creditrisk.data.split import load_splits
from creditrisk.logging_utils import get_logger, setup_logging
from creditrisk.models.zoo import MODEL_SPECS, build_model

logger = get_logger(__name__)

SearchSpace = Callable[[optuna.Trial], dict[str, Any]]


def _xgboost_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 5.0, log=True),
    }


def _lightgbm_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 1e-4, 1.0, log=True),
    }


def _logreg_space(trial: optuna.Trial) -> dict[str, Any]:
    return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}


SEARCH_SPACES: dict[str, SearchSpace] = {
    "xgboost": _xgboost_space,
    "lightgbm": _lightgbm_space,
    "logreg": _logreg_space,
}

# metric name -> (scorer(y, proba), optuna direction)
_METRICS: dict[str, tuple[Callable[[np.ndarray, np.ndarray], float], str]] = {
    "log_loss": (lambda y, p: float(log_loss(y, p, labels=[0, 1])), "minimize"),
    "roc_auc": (lambda y, p: float(roc_auc_score(y, p)), "maximize"),
}


@dataclass(frozen=True)
class TuningResult:
    model: str
    metric: str
    best_value: float
    best_params: dict[str, Any]
    n_trials: int
    n_pruned: int
    seconds: float

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


def make_objective(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: TuningConfig,
    seed: int,
    n_jobs: int = -1,
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective: CV score of ``model`` with the trial's params."""
    if model not in SEARCH_SPACES:
        raise KeyError(f"no search space for {model!r}; expected one of {sorted(SEARCH_SPACES)}")
    if cfg.metric not in _METRICS:
        raise ValueError(f"unknown tuning metric {cfg.metric!r}")
    space = SEARCH_SPACES[model]
    scorer, _ = _METRICS[cfg.metric]
    # Fixed folds across trials: trials are compared on identical data.
    folds = list(StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=seed).split(X, y))

    def objective(trial: optuna.Trial) -> float:
        params = space(trial)
        scores: list[float] = []
        for i, (tr, va) in enumerate(folds):
            pipe = build_model(model, "none", y.iloc[tr].to_numpy(), seed, n_jobs, params)
            pipe.fit(X.iloc[tr], y.iloc[tr])
            scores.append(scorer(y.iloc[va].to_numpy(), pipe.predict_proba(X.iloc[va])[:, 1]))
            trial.report(float(np.mean(scores)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_scores", scores)
        return float(np.mean(scores))

    return objective


def tune(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: TuningConfig,
    seed: int,
    n_jobs: int = -1,
) -> tuple[TuningResult, optuna.Study]:
    """Run the search and return the best parameters plus the full study."""
    _, direction = _METRICS[cfg.metric]
    study = optuna.create_study(
        study_name=f"{model}-{cfg.metric}",
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=10),
        # Don't prune until 10 trials have finished and each has seen 2 folds:
        # one fold alone is too noisy to judge on.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    start = time.perf_counter()
    study.optimize(
        make_objective(model, X, y, cfg, seed, n_jobs),
        n_trials=cfg.n_trials,
        timeout=cfg.timeout_seconds,
        gc_after_trial=True,
    )
    states = [t.state for t in study.trials]
    result = TuningResult(
        model=model,
        metric=cfg.metric,
        best_value=float(study.best_value),
        best_params=dict(study.best_params),
        n_trials=len(study.trials),
        n_pruned=sum(s == optuna.trial.TrialState.PRUNED for s in states),
        seconds=time.perf_counter() - start,
    )
    return result, study


def save_tuning(result: TuningResult, study: optuna.Study, out_dir: str | Path) -> Path:
    """Write ``<model>_best.json`` and ``<model>_trials.csv`` to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{result.model}_best.json"
    best_path.write_text(result.to_json())
    trials = study.trials_dataframe(attrs=("number", "value", "state", "duration", "params"))
    trials.to_csv(out_dir / f"{result.model}_trials.csv", index=False)
    return best_path


def load_best_params(path: str | Path) -> dict[str, Any]:
    """Read the ``best_params`` of a saved tuning result."""
    return dict(json.loads(Path(path).read_text())["best_params"])


def run_tuning(cfg: Config, model: str, n_jobs: int = -1) -> TuningResult:
    """Tune ``model`` on the train split and persist the results under reports/tuning."""
    if model not in MODEL_SPECS:
        raise KeyError(f"unknown model {model!r}")
    X, y = load_splits(cfg.data.processed_dir).xy("train")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logger.info("tuning %s: %d trials max, %s, %d-fold CV", model, cfg.tuning.n_trials,
                cfg.tuning.metric, cfg.tuning.cv_folds)
    result, study = tune(model, X, y, cfg.tuning, cfg.seed, n_jobs)
    path = save_tuning(result, study, Path(cfg.output.reports_dir) / "tuning")
    logger.info("%s best %s=%.5f after %d trials (%d pruned, %.0fs) -> %s", model, result.metric,
                result.best_value, result.n_trials, result.n_pruned, result.seconds, path)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Optuna tuning on the train split")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", required=True, choices=sorted(SEARCH_SPACES))
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    setup_logging()
    run_tuning(Config.from_yaml(args.config), args.model, args.n_jobs)


if __name__ == "__main__":
    main()
