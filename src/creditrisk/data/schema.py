"""Column names and the pandera schema for the cleaned dataset.

The schema is the contract between the data layer and everything downstream:
if a refreshed source file, a bad edit or a buggy transform violates it, the
pipeline stops at load time instead of training on garbage.
"""

from __future__ import annotations

import pandera.pandas as pa

from creditrisk.config import TARGET_COLUMN

MONTHS = range(1, 7)
PAY_STATUS_COLS = [f"pay_{i}" for i in MONTHS]
BILL_COLS = [f"bill_amt{i}" for i in MONTHS]
PAY_AMT_COLS = [f"pay_amt{i}" for i in MONTHS]

CATEGORICAL_COLS = ["sex", "education", "marriage"]
NUMERIC_COLS = ["limit_bal", "age", *PAY_STATUS_COLS, *BILL_COLS, *PAY_AMT_COLS]
FEATURE_COLS = [*CATEGORICAL_COLS, *NUMERIC_COLS]

# Attributes audited for disparate model behaviour. Age is audited in bands.
SENSITIVE_COLS = ["sex", "education", "marriage", "age"]

# Repayment status: -2 no consumption, -1 paid in full, 0 revolving credit,
# 1..8 months of payment delay (9 = "nine months and above" never appears).
PAY_STATUS_MIN, PAY_STATUS_MAX = -2, 8


def _int_col(*checks: pa.Check) -> pa.Column:
    return pa.Column(int, checks=list(checks), nullable=False, coerce=True)


CLEAN_SCHEMA = pa.DataFrameSchema(
    columns={
        "limit_bal": _int_col(pa.Check.gt(0)),
        "sex": _int_col(pa.Check.isin([1, 2])),
        "education": _int_col(pa.Check.isin([1, 2, 3, 4])),
        "marriage": _int_col(pa.Check.isin([1, 2, 3])),
        "age": _int_col(pa.Check.in_range(18, 100)),
        **{c: _int_col(pa.Check.in_range(PAY_STATUS_MIN, PAY_STATUS_MAX)) for c in PAY_STATUS_COLS},
        # Bills can be negative: an overpayment leaves a credit balance.
        **{c: _int_col() for c in BILL_COLS},
        **{c: _int_col(pa.Check.ge(0)) for c in PAY_AMT_COLS},
        TARGET_COLUMN: _int_col(pa.Check.isin([0, 1])),
    },
    index=pa.Index(int, unique=True, name="id"),
    strict=True,
    ordered=False,
    name="credit_default_clean",
)

# Inference input: the same contract minus the label.
FEATURE_SCHEMA = CLEAN_SCHEMA.remove_columns([TARGET_COLUMN]).set_name("credit_default_features")
