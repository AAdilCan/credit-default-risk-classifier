import numpy as np
import pytest

from creditrisk.config import TARGET_COLUMN
from creditrisk.features.preprocess import build_preprocessor, signed_log1p


def test_signed_log1p_symmetry():
    x = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    y = signed_log1p(x)
    assert y[2] == 0.0
    np.testing.assert_allclose(y[:2], -y[[4, 3]])
    assert y[4] == pytest.approx(np.log(101.0))


@pytest.mark.parametrize("kind", ["linear", "tree"])
def test_output_is_finite_dataframe(clean_frame, kind):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    out = build_preprocessor(kind).fit_transform(X)
    assert len(out) == len(X)
    assert out.columns.is_unique
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert TARGET_COLUMN not in out.columns


def test_linear_one_hot_encodes_recent_status(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    out = build_preprocessor("linear").fit_transform(X)
    assert "pay_1" not in out.columns
    assert {"pay_1_-2", "pay_1_0"} <= set(out.columns)
    assert {"sex_1", "sex_2"} <= set(out.columns)


def test_tree_keeps_raw_units(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    out = build_preprocessor("tree").fit_transform(X)
    np.testing.assert_array_equal(out["limit_bal"].to_numpy(), X["limit_bal"].to_numpy())


def test_linear_tolerates_unseen_status_code(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    pre = build_preprocessor("linear").fit(X)
    unseen = X.iloc[:3].copy()
    unseen["pay_1"] = 8
    assert np.isfinite(pre.transform(unseen).to_numpy(dtype=float)).all()


def test_ignores_extra_input_columns(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    pre = build_preprocessor("tree").fit(X)
    assert "noise" not in pre.transform(X.assign(noise=1.0)).columns


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown preprocessor"):
        build_preprocessor("svm")  # type: ignore[arg-type]
