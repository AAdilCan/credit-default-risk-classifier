"""Typed configuration for the credit default pipeline.

Every run is driven by one :class:`Config`. Nested dataclasses group the data,
business-cost, tuning and output settings, and the whole object round-trips
to YAML so a results folder always records exactly what produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

TARGET_COLUMN = "default"


@dataclass
class DataConfig:
    """Dataset location, integrity check and split sizes."""

    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    url: str = (
        "https://archive.ics.uci.edu/static/public/350/"
        "default+of+credit+card+clients.zip"
    )
    sha256: str | None = None
    test_size: float = 0.2
    # Fraction of the *remaining* (non-test) rows held out for validation.
    val_size: float = 0.15

    def __post_init__(self) -> None:
        for name in ("test_size", "val_size"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if self.test_size + self.val_size >= 1.0:
            raise ValueError("test_size + val_size must leave rows for training")


@dataclass
class CostConfig:
    """Per-error costs used for threshold selection and cost reporting."""

    false_negative: float = 5.0
    false_positive: float = 1.0

    def __post_init__(self) -> None:
        if self.false_negative <= 0 or self.false_positive <= 0:
            raise ValueError("misclassification costs must be positive")

    @property
    def bayes_threshold(self) -> float:
        """Cost-optimal threshold for a perfectly calibrated model.

        Predict default when ``p * C_fn > (1 - p) * C_fp``, i.e. when
        ``p > C_fp / (C_fp + C_fn)``. Real models are not perfectly
        calibrated, so this is a reference point, not the tuned threshold.
        """
        return self.false_positive / (self.false_positive + self.false_negative)


@dataclass
class TuningConfig:
    """Optuna search budget."""

    n_trials: int = 40
    cv_folds: int = 5
    timeout_seconds: int | None = 900
    # "log_loss" (minimised) or "roc_auc" (maximised).
    metric: str = "log_loss"

    def __post_init__(self) -> None:
        if self.metric not in ("log_loss", "roc_auc"):
            raise ValueError(f"metric must be 'log_loss' or 'roc_auc', got {self.metric!r}")
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {self.n_trials}")
        if self.cv_folds < 2:
            raise ValueError(f"cv_folds must be >= 2, got {self.cv_folds}")


@dataclass
class OutputConfig:
    """Where fitted models and reports are written."""

    models_dir: str = "models"
    reports_dir: str = "reports"


@dataclass
class Config:
    """Top-level run configuration."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        """Build a config from a nested dict, rejecting unknown keys."""
        return _build(cls, raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)


def _build(cls: type, raw: dict[str, Any]) -> Any:
    """Recursively instantiate dataclass ``cls`` from ``raw``.

    Unknown keys raise instead of being silently dropped, so a typo like
    ``n_trails`` in a YAML file fails loudly rather than running with defaults.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}, got {type(raw).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        default = known[name].default_factory  # type: ignore[misc]
        if callable(default) and is_dataclass(nested := default()):
            kwargs[name] = _build(type(nested), value or {})
        else:
            kwargs[name] = value
    return cls(**kwargs)
