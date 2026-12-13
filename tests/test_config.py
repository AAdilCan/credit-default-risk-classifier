from pathlib import Path

import pytest

from creditrisk.config import Config, CostConfig, DataConfig, TuningConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_loads():
    cfg = Config.from_yaml(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.seed == 42
    assert cfg.data.sha256 is not None
    assert cfg.cost.false_negative == 5.0


def test_yaml_round_trip(tmp_path):
    cfg = Config(seed=7, cost=CostConfig(false_negative=10.0, false_positive=2.0))
    path = tmp_path / "cfg.yaml"
    cfg.to_yaml(path)
    assert Config.from_yaml(path) == cfg


def test_unknown_key_rejected():
    with pytest.raises(KeyError, match="n_trails"):
        Config.from_dict({"tuning": {"n_trails": 5}})


def test_unknown_top_level_key_rejected():
    with pytest.raises(KeyError):
        Config.from_dict({"sed": 1})


def test_partial_section_keeps_defaults():
    cfg = Config.from_dict({"data": {"test_size": 0.25}})
    assert cfg.data.test_size == 0.25
    assert cfg.data.val_size == DataConfig().val_size


@pytest.mark.parametrize("kwargs", [
    {"test_size": 0.0},
    {"test_size": 1.0},
    {"val_size": -0.1},
    {"test_size": 0.6, "val_size": 0.4},
])
def test_invalid_split_sizes(kwargs):
    with pytest.raises(ValueError):
        DataConfig(**kwargs)


def test_invalid_costs():
    with pytest.raises(ValueError):
        CostConfig(false_negative=0.0)


def test_invalid_tuning():
    with pytest.raises(ValueError):
        TuningConfig(cv_folds=1)


def test_bayes_threshold():
    assert CostConfig(false_negative=5.0, false_positive=1.0).bayes_threshold == pytest.approx(1 / 6)
    assert CostConfig(false_negative=1.0, false_positive=1.0).bayes_threshold == pytest.approx(0.5)
