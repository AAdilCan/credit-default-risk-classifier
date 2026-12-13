import pandas as pd
from pandera.errors import SchemaError, SchemaErrors
import pytest

from creditrisk.config import TARGET_COLUMN
from creditrisk.data import load
from creditrisk.data.load import clean, load_clean, standardise_columns
from creditrisk.data.schema import CLEAN_SCHEMA, FEATURE_COLS


def test_standardise_columns_renames(raw_frame, clean_frame):
    df = standardise_columns(raw_frame)
    assert df.index.name == "id"
    assert "pay_1" in df.columns and "pay_0" not in df.columns
    assert TARGET_COLUMN in df.columns
    assert set(df.columns) == set(clean_frame.columns)


def test_standardise_columns_missing_raises(raw_frame):
    with pytest.raises(KeyError, match="PAY_0"):
        standardise_columns(raw_frame.drop(columns="PAY_0"))


def test_clean_folds_undocumented_codes(clean_frame):
    df = clean_frame.copy()
    df.iloc[0, df.columns.get_loc("education")] = 0
    df.iloc[1, df.columns.get_loc("education")] = 6
    df.iloc[2, df.columns.get_loc("marriage")] = 0
    out = clean(df)
    assert set(out["education"].unique()) <= {1, 2, 3, 4}
    assert set(out["marriage"].unique()) <= {1, 2, 3}
    assert out.loc[df.index[0], "education"] == load.EDUCATION_OTHER
    assert out.loc[df.index[2], "marriage"] == load.MARRIAGE_OTHER


def test_clean_drops_exact_duplicates_only(clean_frame):
    dup = clean_frame.iloc[[0]].copy()
    dup.index = pd.Index([10_000], name="id")
    near = dup.copy()
    near.index = pd.Index([10_001], name="id")
    near[TARGET_COLUMN] = 1 - near[TARGET_COLUMN]  # same features, different label
    out = clean(pd.concat([clean_frame, dup, near]))
    assert 10_000 not in out.index
    assert 10_001 in out.index


def test_clean_does_not_mutate_input(clean_frame):
    df = clean_frame.copy()
    df.iloc[0, df.columns.get_loc("education")] = 5
    clean(df)
    assert df.iloc[0]["education"] == 5


def test_schema_accepts_clean_frame(clean_frame):
    CLEAN_SCHEMA.validate(clean_frame)


@pytest.mark.parametrize("column,value", [
    ("sex", 3),
    ("education", 0),
    ("pay_1", 9),
    ("pay_amt1", -5),
    ("limit_bal", 0),
    (TARGET_COLUMN, 2),
])
def test_schema_rejects_bad_values(clean_frame, column, value):
    df = clean_frame.copy()
    df.iloc[0, df.columns.get_loc(column)] = value
    with pytest.raises((SchemaError, SchemaErrors)):
        CLEAN_SCHEMA.validate(df)


def test_schema_rejects_extra_column(clean_frame):
    with pytest.raises((SchemaError, SchemaErrors)):
        CLEAN_SCHEMA.validate(clean_frame.assign(leak=1))


def test_schema_accepts_negative_bills(clean_frame):
    df = clean_frame.copy()
    df["bill_amt3"] = -1_000
    CLEAN_SCHEMA.validate(df)


def test_feature_cols_exclude_target():
    assert TARGET_COLUMN not in FEATURE_COLS
    assert len(FEATURE_COLS) == 23


def test_load_clean_uses_cache(tmp_path, raw_frame, monkeypatch):
    xls = tmp_path / "raw.xls"
    xls.write_bytes(b"placeholder")
    calls = []

    def fake_read(path):
        calls.append(path)
        return raw_frame

    monkeypatch.setattr(load, "read_raw_xls", fake_read)
    first = load_clean(xls, cache_dir=tmp_path / "cache")
    second = load_clean(xls, cache_dir=tmp_path / "cache")
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)
