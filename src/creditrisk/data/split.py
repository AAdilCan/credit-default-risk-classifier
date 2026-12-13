"""Stratified train / validation / test split and the ``prepare`` entry point.

Roles of each split:

* **train** — cross-validated model comparison and Optuna tuning.
* **val** — fitting probability calibration and choosing the decision
  threshold. Keeping this separate from train stops the threshold from being
  tuned on predictions the model has already memorised.
* **test** — touched once, for the final numbers.

The dataset has no usable time axis (every client covers the same six
months), so a random stratified split is appropriate here; a temporal split
would be the right call for a production scorecard.

    python -m creditrisk.data.split --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from creditrisk.config import TARGET_COLUMN, Config, DataConfig
from creditrisk.data.download import download_dataset
from creditrisk.data.load import load_clean
from creditrisk.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class DataSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def xy(self, name: str) -> tuple[pd.DataFrame, pd.Series]:
        """Return ``(X, y)`` for one split."""
        if name not in SPLIT_NAMES:
            raise KeyError(f"unknown split {name!r}; expected one of {SPLIT_NAMES}")
        frame: pd.DataFrame = getattr(self, name)
        return frame.drop(columns=TARGET_COLUMN), frame[TARGET_COLUMN]

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "rows": int(len(frame)),
                "default_rate": round(float(frame[TARGET_COLUMN].mean()), 4),
            }
            for name, frame in zip(SPLIT_NAMES, (self.train, self.val, self.test))
        }


def stratified_split(df: pd.DataFrame, cfg: DataConfig, seed: int) -> DataSplits:
    """Split ``df`` into train/val/test, preserving the default rate in each."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"target column {TARGET_COLUMN!r} not in frame")
    rest, test = train_test_split(
        df, test_size=cfg.test_size, stratify=df[TARGET_COLUMN], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=cfg.val_size, stratify=rest[TARGET_COLUMN], random_state=seed
    )
    return DataSplits(train=train, val=val, test=test)


def save_splits(splits: DataSplits, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        getattr(splits, name).to_parquet(out_dir / f"{name}.parquet")
    (out_dir / "split_summary.json").write_text(json.dumps(splits.summary(), indent=2))


def load_splits(out_dir: str | Path) -> DataSplits:
    out_dir = Path(out_dir)
    missing = [n for n in SPLIT_NAMES if not (out_dir / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(
            f"missing splits {missing} in {out_dir}; run `python -m creditrisk.data.split` first"
        )
    return DataSplits(**{n: pd.read_parquet(out_dir / f"{n}.parquet") for n in SPLIT_NAMES})


def prepare(cfg: Config) -> DataSplits:
    """Download (if needed), clean, validate, split and persist the dataset."""
    xls = download_dataset(cfg.data)
    df = load_clean(xls, cache_dir=cfg.data.processed_dir)
    splits = stratified_split(df, cfg.data, cfg.seed)
    save_splits(splits, cfg.data.processed_dir)
    for name, stats in splits.summary().items():
        logger.info("%-5s rows=%5d default_rate=%.4f", name, stats["rows"], stats["default_rate"])
    return splits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test splits")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)
    setup_logging()
    prepare(Config.from_yaml(args.config))


if __name__ == "__main__":
    main()
