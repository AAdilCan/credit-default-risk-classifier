import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score

from creditrisk.config import TARGET_COLUMN
from creditrisk.models.zoo import MODEL_SPECS, STRATEGIES, build_model, positive_class_weight


@pytest.fixture
def xy(clean_frame):
    return clean_frame.drop(columns=TARGET_COLUMN), clean_frame[TARGET_COLUMN]


def test_positive_class_weight():
    assert positive_class_weight(np.array([1, 0, 0, 0])) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        positive_class_weight(np.zeros(5))


@pytest.mark.parametrize("model", sorted(MODEL_SPECS))
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_combination_fits_and_predicts(xy, model, strategy):
    X, y = xy
    pipe = build_model(model, strategy, y.to_numpy(), seed=0, n_jobs=1)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))
    # The synthetic label depends on pay_1, so every model should rank above chance.
    assert roc_auc_score(y, proba) > 0.6


def test_smote_only_present_for_smote_strategy(xy):
    _, y = xy
    for strategy in STRATEGIES:
        pipe = build_model("logreg", strategy, y.to_numpy())
        has_smote = any(isinstance(step, SMOTE) for _, step in pipe.steps)
        assert has_smote == (strategy == "smote")


def test_same_weight_expressed_per_library(xy):
    _, y = xy
    w = positive_class_weight(y.to_numpy())
    xgb = build_model("xgboost", "class_weight", y.to_numpy()).named_steps["model"]
    assert xgb.get_params()["scale_pos_weight"] == pytest.approx(w)
    for name in ("logreg", "random_forest", "lightgbm"):
        clf = build_model(name, "class_weight", y.to_numpy()).named_steps["model"]
        assert clf.get_params()["class_weight"] == {0: 1.0, 1: pytest.approx(w)}
        unweighted = build_model(name, "none", y.to_numpy()).named_steps["model"]
        assert unweighted.get_params()["class_weight"] is None


def test_smote_does_not_resample_at_predict_time(xy):
    X, y = xy
    pipe = build_model("logreg", "smote", y.to_numpy()).fit(X, y)
    assert len(pipe.predict_proba(X.iloc[:17])) == 17


def test_unknown_names_raise(xy):
    _, y = xy
    with pytest.raises(KeyError):
        build_model("svm", "none", y.to_numpy())
    with pytest.raises(ValueError):
        build_model("logreg", "undersample", y.to_numpy())  # type: ignore[arg-type]
