"""Column-wise preprocessing, specialised per model family.

Two flavours, because the model families want different things:

``linear``
    Money columns are heavy-tailed (max limit 1M NT$, median 140k) and bills
    can be negative, so they go through a signed log before scaling. The
    categoricals and the most recent repayment status are one-hot encoded:
    ``pay_1`` mixes non-ordinal codes (-2 no use, -1 paid in full, 0 revolving)
    with an ordinal delay count, and it is the strongest feature, so a single
    linear coefficient on it would waste most of its signal.

``tree``
    Trees are invariant to monotone transforms and split integer-coded
    categories fine, so everything passes through untouched. Skipping
    scaling also keeps SHAP values in the original units.

Both start with :class:`FeatureEngineer`, so the full transform lives inside
the model pipeline and is re-applied identically at inference time.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from creditrisk.data.schema import (
    BILL_COLS,
    CATEGORICAL_COLS,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
)
from creditrisk.features.engineering import ENGINEERED_COLS, FeatureEngineer

PreprocessorKind = Literal["linear", "tree"]

MONEY_COLS = ["limit_bal", *BILL_COLS, *PAY_AMT_COLS]
ONEHOT_COLS = [*CATEGORICAL_COLS, "pay_1"]
# pay_2..pay_6 stay numeric for the linear model; the delay summary features
# already capture most of what they add beyond pay_1.
PLAIN_NUMERIC_COLS = ["age", *PAY_STATUS_COLS[1:], *ENGINEERED_COLS]


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """``sign(x) * log1p(|x|)`` — a log that tolerates zero and negatives."""
    return np.sign(x) * np.log1p(np.abs(x))


def _linear_columns() -> ColumnTransformer:
    money = Pipeline([
        ("signed_log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("money", money, MONEY_COLS),
            ("numeric", StandardScaler(), PLAIN_NUMERIC_COLS),
            # handle_unknown="ignore" so a status code unseen in training (pay_1
            # never takes 9 here, but a refreshed file might) encodes as all-zero
            # instead of crashing at inference.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _tree_columns() -> ColumnTransformer:
    cols = [*CATEGORICAL_COLS, *MONEY_COLS, *PLAIN_NUMERIC_COLS, "pay_1"]
    return ColumnTransformer(
        [("passthrough", "passthrough", cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessor(kind: PreprocessorKind) -> Pipeline:
    """Return an unfitted ``FeatureEngineer -> ColumnTransformer`` pipeline.

    Output is a pandas DataFrame so feature names survive into the model and
    into SHAP plots.
    """
    if kind == "linear":
        columns = _linear_columns()
    elif kind == "tree":
        columns = _tree_columns()
    else:
        raise ValueError(f"unknown preprocessor kind {kind!r}; expected 'linear' or 'tree'")
    pipe = Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])
    return pipe.set_output(transform="pandas")
