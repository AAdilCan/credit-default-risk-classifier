import json

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from creditrisk.config import TARGET_COLUMN
from creditrisk.train import (
    ModelBundle,
    bundle_path,
    load_bundle,
    resolve_params,
    save_bundle,
    train_final,
    validate_features,
)


def test_train_save_load_roundtrip(project_cfg):
    bundle = train_final(project_cfg, "logreg", n_jobs=1)
    assert bundle.threshold == pytest.approx(project_cfg.cost.bayes_threshold)
    assert bundle.metadata["model"] == "logreg"
    assert bundle.metadata["train_rows"] > 0

    path = save_bundle(bundle, bundle_path(project_cfg, "logreg"))
    loaded = load_bundle(path)
    X = pd.read_parquet(f"{project_cfg.data.processed_dir}/val.parquet").drop(columns=TARGET_COLUMN)
    np.testing.assert_allclose(loaded.predict_proba(X), bundle.predict_proba(X))


def test_predict_returns_flags_on_threshold(project_cfg):
    bundle = train_final(project_cfg, "logreg", n_jobs=1)
    X = pd.read_parquet(f"{project_cfg.data.processed_dir}/val.parquet")
    out = bundle.predict(X)  # label column present: must be ignored
    assert list(out.columns) == ["default_proba", "flag"]
    assert out.index.equals(X.index)
    assert ((out.default_proba >= bundle.threshold) == out.flag.astype(bool)).all()


def test_resolve_params_precedence(project_cfg, tmp_path):
    assert resolve_params(project_cfg, "xgboost") == {}
    tuned = tmp_path / "reports" / "tuning" / "xgboost_best.json"
    tuned.parent.mkdir(parents=True)
    tuned.write_text(json.dumps({"best_params": {"max_depth": 3}}))
    assert resolve_params(project_cfg, "xgboost") == {"max_depth": 3}
    explicit = tmp_path / "p.json"
    explicit.write_text(json.dumps({"best_params": {"max_depth": 6}}))
    assert resolve_params(project_cfg, "xgboost", explicit) == {"max_depth": 6}


def test_validate_features_rejects_bad_input(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN)
    with pytest.raises(KeyError, match="pay_1"):
        validate_features(X.drop(columns="pay_1"))
    bad = X.copy()
    bad.iloc[0, bad.columns.get_loc("sex")] = 7
    with pytest.raises(pandera.errors.SchemaError):
        validate_features(bad)


def test_validate_features_accepts_unnamed_index(clean_frame):
    X = clean_frame.drop(columns=TARGET_COLUMN).reset_index(drop=True)
    assert validate_features(X).index.name == "id"


def test_load_bundle_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.joblib")
    import joblib
    joblib.dump({"not": "a bundle"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        load_bundle(tmp_path / "x.joblib")
    joblib.dump(ModelBundle(pipeline=None, threshold=0.5, metadata={"bundle_format": 99}),
                tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="format"):
        load_bundle(tmp_path / "old.joblib")
