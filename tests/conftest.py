"""Synthetic data shaped like the cleaned UCI frame, so tests never need the download."""

import numpy as np
import pandas as pd
import pytest

from creditrisk.config import TARGET_COLUMN
from creditrisk.data.schema import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS


def make_clean_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    limit = rng.choice([20_000, 50_000, 140_000, 500_000], size=n)
    df = pd.DataFrame({
        "limit_bal": limit,
        "sex": rng.integers(1, 3, n),
        "education": rng.integers(1, 5, n),
        "marriage": rng.integers(1, 4, n),
        "age": rng.integers(21, 75, n),
    })
    for c in PAY_STATUS_COLS:
        df[c] = rng.choice([-2, -1, 0, 0, 0, 1, 2, 3], size=n)
    for c in BILL_COLS:
        df[c] = (rng.uniform(-0.05, 1.1, n) * limit).astype(int)
    for c in PAY_AMT_COLS:
        df[c] = (rng.uniform(0, 0.2, n) * limit).astype(int)
    # Make the label depend on recent delay so models have something to learn.
    logit = -1.6 + 0.9 * np.clip(df["pay_1"], 0, None) + rng.normal(0, 0.5, n)
    df[TARGET_COLUMN] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df.index = pd.Index(np.arange(1, n + 1), name="id")
    return df


@pytest.fixture
def clean_frame() -> pd.DataFrame:
    return make_clean_frame()


@pytest.fixture
def raw_frame(clean_frame: pd.DataFrame) -> pd.DataFrame:
    """The same data with the original UCI column names and layout."""
    raw = clean_frame.reset_index()
    raw.columns = [c.upper() for c in raw.columns]
    return raw.rename(columns={"PAY_1": "PAY_0", "DEFAULT": "default payment next month"})


@pytest.fixture
def project_cfg(tmp_path):
    """A Config whose data/models/reports dirs live in tmp_path, with splits already saved."""
    from creditrisk.config import Config
    from creditrisk.data.split import save_splits, stratified_split

    cfg = Config.from_dict({
        "seed": 0,
        "data": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
        },
        "tuning": {"n_trials": 3, "cv_folds": 3, "timeout_seconds": 60},
        "output": {"models_dir": str(tmp_path / "models"), "reports_dir": str(tmp_path / "reports")},
    })
    save_splits(stratified_split(make_clean_frame(n=600, seed=1), cfg.data, cfg.seed),
                cfg.data.processed_dir)
    return cfg
