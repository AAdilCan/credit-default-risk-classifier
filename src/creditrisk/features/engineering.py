"""Domain features derived from the six-month billing and repayment history.

The raw data gives each month separately; the model has to discover on its own
that "bill went up while payments stopped" is bad news. These features encode
that directly. All of them are row-wise and stateless, so the transformer
learns nothing in ``fit`` and is safe to apply before a CV split.

Month index 1 is the most recent (September 2005). ``pay_amt{i}`` is the amount
paid during month i, which settles the statement issued the month before,
``bill_amt{i+1}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from creditrisk.data.schema import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS

ENGINEERED_COLS = [
    "util_recent",
    "util_mean",
    "util_max",
    "bill_growth",
    "pay_ratio_recent",
    "pay_ratio_mean",
    "paid_to_billed",
    "months_delayed",
    "max_delay",
    "recent_delay_jump",
    "months_no_consumption",
    "months_paid_full",
]

# Utilisation above 100% happens (over-limit, fees), but values past this are
# a handful of extreme rows that would dominate a linear model's scale.
_UTIL_CLIP = (-1.0, 3.0)
_RATIO_CLIP = (0.0, 2.0)


def _safe_ratio(num: np.ndarray, den: np.ndarray, *, nothing_owed: float) -> np.ndarray:
    """``num / den`` where ``den > 0``; ``nothing_owed`` where nothing was billed.

    A zero or negative bill means the client owed nothing, so any payment
    trivially "covers" it — treating that as a ratio of 1 (fully paid) is the
    right semantics and avoids division by zero.
    """
    out = np.full(num.shape, nothing_owed, dtype=float)
    owed = den > 0
    np.divide(num, den, out=out, where=owed)
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with :data:`ENGINEERED_COLS` appended."""
    out = df.copy()
    limit = df["limit_bal"].to_numpy(dtype=float)
    bills = df[BILL_COLS].to_numpy(dtype=float)
    pays = df[PAY_AMT_COLS].to_numpy(dtype=float)
    status = df[PAY_STATUS_COLS].to_numpy(dtype=float)

    util = bills / limit[:, None]
    out["util_recent"] = np.clip(util[:, 0], *_UTIL_CLIP)
    out["util_mean"] = np.clip(util.mean(axis=1), *_UTIL_CLIP)
    out["util_max"] = np.clip(util.max(axis=1), *_UTIL_CLIP)
    # Balance change over the window relative to the limit: positive means the
    # client is accumulating debt.
    out["bill_growth"] = np.clip((bills[:, 0] - bills[:, -1]) / limit, *_UTIL_CLIP)

    # pay_amt[i] settles bill[i+1]; the oldest payment has no bill in the window.
    ratios = np.clip(_safe_ratio(pays[:, :-1], bills[:, 1:], nothing_owed=1.0), *_RATIO_CLIP)
    out["pay_ratio_recent"] = ratios[:, 0]
    out["pay_ratio_mean"] = ratios.mean(axis=1)
    out["paid_to_billed"] = np.clip(
        _safe_ratio(pays[:, :-1].sum(axis=1), np.clip(bills[:, 1:], 0, None).sum(axis=1),
                    nothing_owed=1.0),
        *_RATIO_CLIP,
    )

    delay = np.clip(status, 0, None)
    out["months_delayed"] = (delay > 0).sum(axis=1)
    out["max_delay"] = delay.max(axis=1)
    # Did the most recent month get worse than the client's own history?
    out["recent_delay_jump"] = delay[:, 0] - delay[:, 1:].mean(axis=1)
    out["months_no_consumption"] = (status == -2).sum(axis=1)
    out["months_paid_full"] = (status == -1).sum(axis=1)
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """sklearn wrapper around :func:`add_engineered_features`."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureEngineer":
        missing = set(BILL_COLS + PAY_AMT_COLS + PAY_STATUS_COLS + ["limit_bal"]) - set(X.columns)
        if missing:
            raise KeyError(f"FeatureEngineer needs columns {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Restrict to the fitted columns so extra inputs (an ID, a leaked
        # label) can never change the output schema between fit and predict.
        cols = list(self.feature_names_in_)
        missing = set(cols) - set(X.columns)
        if missing:
            raise KeyError(f"input is missing fitted columns {sorted(missing)}")
        return add_engineered_features(X[cols])

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray([*self.feature_names_in_, *ENGINEERED_COLS], dtype=object)
