"""Fit a final model on the train split and persist it as a self-describing bundle.

A bundle is what inference needs and nothing else: the fitted pipeline, the
decision threshold, and metadata that says how it was produced (model,
hyperparameters, training rows, library versions, config). The threshold
starts at the Bayes value for the configured costs; calibration and the
validation-tuned threshold replace it in the evaluation stage.

Bundles are written with joblib, which unpickles arbitrary code on load.
Only load bundles this project produced.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from creditrisk import __version__
from creditrisk.config import Config
from creditrisk.data.schema import FEATURE_COLS, FEATURE_SCHEMA
from creditrisk.data.split import load_splits
from creditrisk.logging_utils import get_logger
from creditrisk.models.tuning import load_best_params
from creditrisk.models.zoo import MODEL_SPECS, Strategy, build_model

logger = get_logger(__name__)

BUNDLE_FORMAT = 1


@dataclass
class ModelBundle:
    """A fitted pipeline plus everything needed to use it correctly."""

    pipeline: Any
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Default probability for each row of a feature frame."""
        X = validate_features(X)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Probabilities and flag decisions, indexed like ``X``."""
        proba = self.predict_proba(X)
        return pd.DataFrame(
            {"default_proba": proba, "flag": (proba >= self.threshold).astype(int)},
            index=X.index,
        )


def validate_features(X: pd.DataFrame) -> pd.DataFrame:
    """Check an inference frame against the feature schema.

    Extra columns (an ID, the label) are dropped before validation so callers
    can pass a full record; missing or out-of-range columns raise a
    ``pandera`` error that names the offending column and values.
    """
    missing = [c for c in FEATURE_COLS if c not in X.columns]
    if missing:
        raise KeyError(f"input is missing feature columns {missing}")
    frame = X[FEATURE_COLS]
    if frame.index.name != "id":
        frame = frame.rename_axis("id")
    return FEATURE_SCHEMA.validate(frame)


def resolve_params(cfg: Config, model: str, params_file: str | Path | None = None) -> dict[str, Any]:
    """Explicit params file > saved tuning result > hand-picked defaults (empty dict)."""
    if params_file is not None:
        return load_best_params(params_file)
    tuned = Path(cfg.output.reports_dir) / "tuning" / f"{model}_best.json"
    if tuned.exists():
        logger.info("using tuned parameters from %s", tuned)
        return load_best_params(tuned)
    logger.info("no tuning result for %s, using default hyperparameters", model)
    return {}


def train_final(
    cfg: Config,
    model: str,
    params: dict[str, Any] | None = None,
    strategy: Strategy = "none",
    n_jobs: int = -1,
) -> ModelBundle:
    """Fit ``model`` on the full train split and wrap it in a :class:`ModelBundle`."""
    if model not in MODEL_SPECS:
        raise KeyError(f"unknown model {model!r}; expected one of {sorted(MODEL_SPECS)}")
    X, y = load_splits(cfg.data.processed_dir).xy("train")
    pipe = build_model(model, strategy, y.to_numpy(), cfg.seed, n_jobs, params)
    start = time.perf_counter()
    pipe.fit(X, y)
    elapsed = time.perf_counter() - start
    logger.info("fitted %s on %d rows in %.1fs", model, len(X), elapsed)

    metadata = {
        "bundle_format": BUNDLE_FORMAT,
        "model": model,
        "strategy": strategy,
        "params": params or {},
        "threshold_source": "bayes",
        "calibration": None,
        "train_rows": int(len(X)),
        "train_default_rate": float(y.mean()),
        "fit_seconds": round(elapsed, 2),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "config": cfg.to_dict(),
    }
    return ModelBundle(pipeline=pipe, threshold=cfg.cost.bayes_threshold, metadata=metadata)


def bundle_path(cfg: Config, model: str) -> Path:
    return Path(cfg.output.models_dir) / f"{model}.joblib"


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    logger.info("saved bundle to %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


def load_bundle(path: str | Path) -> ModelBundle:
    """Load a bundle and warn if it was produced by a different sklearn version."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no model bundle at {path}; run `creditrisk train` first")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    if bundle.metadata.get("bundle_format") != BUNDLE_FORMAT:
        raise ValueError(f"{path} has bundle format {bundle.metadata.get('bundle_format')}, "
                         f"expected {BUNDLE_FORMAT}")
    trained_with = bundle.metadata.get("versions", {}).get("sklearn")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning("bundle trained with sklearn %s, running %s", trained_with, sklearn.__version__)
    return bundle
