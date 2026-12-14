"""Candidate models and the imbalance strategies they can be combined with.

Every candidate is built as one ``imblearn`` pipeline::

    engineer -> columns -> [SMOTE] -> classifier

Using ``imblearn.pipeline.Pipeline`` instead of sklearn's matters for SMOTE:
samplers only run during ``fit``, so synthetic rows are generated from the
training folds and never leak into validation folds or into ``predict``.

Imbalance strategies:

``none``
    Train on the data as is (22% positives).
``class_weight``
    Up-weight positives by ``n_neg / n_pos`` (about 3.5). All four models get
    the *same* weight, expressed in each library's own parameter, so the
    comparison isolates the model rather than how each library defines
    "balanced".
``smote``
    Oversample positives to parity with SMOTE after preprocessing. SMOTE
    interpolates, so one-hot and integer-coded columns receive fractional
    values for synthetic rows; that is a known weakness and part of what the
    comparison measures.

Default hyperparameters are sensible hand-picked values, not tuned ones.
Tuning happens later, only for the configurations that win this comparison.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from creditrisk.features.preprocess import PreprocessorKind, build_preprocessor

Strategy = Literal["none", "class_weight", "smote"]
STRATEGIES: tuple[Strategy, ...] = ("none", "class_weight", "smote")

# factory(seed, positive_weight, n_jobs) -> unfitted classifier.
# positive_weight is None when no re-weighting should be applied.
ClassifierFactory = Callable[[int, float | None, int], ClassifierMixin]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    preprocessor: PreprocessorKind
    factory: ClassifierFactory


def _class_weight(w: float | None) -> dict[int, float] | None:
    return None if w is None else {0: 1.0, 1: w}


def _logreg(seed: int, w: float | None, n_jobs: int) -> ClassifierMixin:
    return LogisticRegression(
        C=1.0, max_iter=2000, class_weight=_class_weight(w), random_state=seed
    )


def _random_forest(seed: int, w: float | None, n_jobs: int) -> ClassifierMixin:
    # min_samples_leaf keeps leaves from memorising single clients, which
    # otherwise makes RF probabilities extremely overconfident.
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight=_class_weight(w),
        n_jobs=n_jobs,
        random_state=seed,
    )


def _xgboost(seed: int, w: float | None, n_jobs: int) -> ClassifierMixin:
    return XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=1.0 if w is None else w,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=n_jobs,
        random_state=seed,
    )


def _lightgbm(seed: int, w: float | None, n_jobs: int) -> ClassifierMixin:
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight=_class_weight(w),
        n_jobs=n_jobs,
        random_state=seed,
        verbose=-1,
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec("logreg", "linear", _logreg),
        ModelSpec("random_forest", "tree", _random_forest),
        ModelSpec("xgboost", "tree", _xgboost),
        ModelSpec("lightgbm", "tree", _lightgbm),
    )
}


def positive_class_weight(y: np.ndarray) -> float:
    """``n_neg / n_pos`` — the weight that gives both classes equal total mass."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        raise ValueError("need both classes present to compute a class weight")
    return (y.size - n_pos) / n_pos


def build_model(
    name: str,
    strategy: Strategy,
    y_train: np.ndarray,
    seed: int = 42,
    n_jobs: int = -1,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Return an unfitted ``engineer -> columns -> [SMOTE] -> classifier`` pipeline.

    ``y_train`` is only used to derive the class weight for the
    ``class_weight`` strategy; pass the labels of the data the pipeline will
    be fitted on. ``params`` overrides classifier hyperparameters (e.g. the
    best Optuna trial) on top of the hand-picked defaults.
    """
    if name not in MODEL_SPECS:
        raise KeyError(f"unknown model {name!r}; expected one of {sorted(MODEL_SPECS)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")

    spec = MODEL_SPECS[name]
    weight = positive_class_weight(y_train) if strategy == "class_weight" else None
    # imblearn refuses nested Pipelines as intermediate steps, so the
    # preprocessor's steps (already configured for pandas output) are inlined.
    steps: list[tuple[str, object]] = list(build_preprocessor(spec.preprocessor).steps)
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=seed)))
    classifier = spec.factory(seed, weight, n_jobs)
    if params:
        unknown = set(params) - set(classifier.get_params())
        if unknown:
            raise ValueError(f"{name} does not accept parameters {sorted(unknown)}")
        classifier.set_params(**params)
    steps.append(("model", classifier))
    return Pipeline(steps)
