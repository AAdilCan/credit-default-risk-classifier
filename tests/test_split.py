import pytest

from creditrisk.config import TARGET_COLUMN, DataConfig
from creditrisk.data.split import load_splits, save_splits, stratified_split


@pytest.fixture
def splits(clean_frame):
    return stratified_split(clean_frame, DataConfig(test_size=0.2, val_size=0.25), seed=0)


def test_splits_are_disjoint_and_complete(splits, clean_frame):
    idx = [set(s.index) for s in (splits.train, splits.val, splits.test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert set().union(*idx) == set(clean_frame.index)


def test_split_sizes(splits, clean_frame):
    assert len(splits.test) == pytest.approx(0.2 * len(clean_frame), abs=1)
    assert len(splits.val) == pytest.approx(0.25 * 0.8 * len(clean_frame), abs=1)


def test_stratification_preserves_rate(splits, clean_frame):
    overall = clean_frame[TARGET_COLUMN].mean()
    for frame in (splits.train, splits.val, splits.test):
        assert frame[TARGET_COLUMN].mean() == pytest.approx(overall, abs=0.03)


def test_split_is_deterministic(clean_frame):
    cfg = DataConfig()
    a = stratified_split(clean_frame, cfg, seed=1)
    b = stratified_split(clean_frame, cfg, seed=1)
    assert list(a.test.index) == list(b.test.index)


def test_xy(splits):
    X, y = splits.xy("val")
    assert TARGET_COLUMN not in X.columns
    assert len(X) == len(y)
    with pytest.raises(KeyError):
        splits.xy("holdout")


def test_save_load_round_trip(tmp_path, splits):
    save_splits(splits, tmp_path)
    loaded = load_splits(tmp_path)
    assert loaded.summary() == splits.summary()
    assert (tmp_path / "split_summary.json").exists()


def test_load_splits_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="creditrisk.data.split"):
        load_splits(tmp_path)


def test_missing_target_raises(clean_frame):
    with pytest.raises(KeyError):
        stratified_split(clean_frame.drop(columns=TARGET_COLUMN), DataConfig(), seed=0)
