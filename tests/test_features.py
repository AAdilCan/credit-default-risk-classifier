import numpy as np
import pandas as pd
import pytest

from creditrisk.data.schema import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS
from creditrisk.features.engineering import (
    ENGINEERED_COLS,
    FeatureEngineer,
    add_engineered_features,
)


def _row(limit=100_000, bills=(50_000,) * 6, pays=(5_000,) * 6, status=(0,) * 6) -> pd.DataFrame:
    data = {"limit_bal": [limit]}
    data.update({c: [v] for c, v in zip(BILL_COLS, bills)})
    data.update({c: [v] for c, v in zip(PAY_AMT_COLS, pays)})
    data.update({c: [v] for c, v in zip(PAY_STATUS_COLS, status)})
    return pd.DataFrame(data)


def test_all_engineered_columns_added(clean_frame):
    out = add_engineered_features(clean_frame)
    assert list(out.columns[-len(ENGINEERED_COLS):]) == ENGINEERED_COLS
    assert not out[ENGINEERED_COLS].isna().any().any()
    assert np.isfinite(out[ENGINEERED_COLS].to_numpy()).all()


def test_utilisation_and_growth():
    out = add_engineered_features(_row(bills=(80_000, 50_000, 50_000, 50_000, 50_000, 20_000)))
    assert out.loc[0, "util_recent"] == pytest.approx(0.8)
    assert out.loc[0, "util_mean"] == pytest.approx(0.5)
    assert out.loc[0, "util_max"] == pytest.approx(0.8)
    assert out.loc[0, "bill_growth"] == pytest.approx(0.6)


def test_pay_ratio_uses_previous_months_bill():
    # pay_amt1 (10k) settles bill_amt2 (40k) -> 0.25, not bill_amt1.
    out = add_engineered_features(_row(bills=(100_000, 40_000, 40_000, 40_000, 40_000, 40_000),
                                       pays=(10_000,) * 6))
    assert out.loc[0, "pay_ratio_recent"] == pytest.approx(0.25)


def test_zero_or_negative_bill_counts_as_fully_paid():
    out = add_engineered_features(_row(bills=(0, 0, -500, 0, 0, 0), pays=(0,) * 6))
    assert out.loc[0, "pay_ratio_recent"] == 1.0
    assert out.loc[0, "pay_ratio_mean"] == 1.0
    assert out.loc[0, "paid_to_billed"] == 1.0


def test_extreme_values_are_clipped():
    out = add_engineered_features(_row(limit=10_000, bills=(500_000,) * 6, pays=(10_000_000,) * 6))
    assert out.loc[0, "util_recent"] == 3.0
    assert out.loc[0, "pay_ratio_recent"] == 2.0


def test_delay_features():
    out = add_engineered_features(_row(status=(3, 0, -1, -2, -2, 1)))
    assert out.loc[0, "months_delayed"] == 2
    assert out.loc[0, "max_delay"] == 3
    assert out.loc[0, "months_no_consumption"] == 2
    assert out.loc[0, "months_paid_full"] == 1
    # recent 3 vs mean(clip(0,-1,-2,-2,1)) = 0.2
    assert out.loc[0, "recent_delay_jump"] == pytest.approx(2.8)


def test_does_not_mutate_input(clean_frame):
    before = clean_frame.copy()
    add_engineered_features(clean_frame)
    pd.testing.assert_frame_equal(clean_frame, before)


def test_transformer_feature_names(clean_frame):
    fe = FeatureEngineer().fit(clean_frame)
    out = fe.transform(clean_frame)
    assert list(fe.get_feature_names_out()) == list(out.columns)


def test_transformer_requires_columns(clean_frame):
    with pytest.raises(KeyError, match="bill_amt1"):
        FeatureEngineer().fit(clean_frame.drop(columns="bill_amt1"))
