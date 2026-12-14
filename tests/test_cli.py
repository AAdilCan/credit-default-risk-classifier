import json

import pandas as pd
import pytest
from click.testing import CliRunner

from creditrisk.cli import cli
from creditrisk.config import TARGET_COLUMN


@pytest.fixture
def cfg_file(project_cfg, tmp_path):
    path = tmp_path / "cfg.yaml"
    project_cfg.to_yaml(path)
    return path


def invoke(cfg_file, *args):
    result = CliRunner().invoke(cli, ["--config", str(cfg_file), *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


def test_train_evaluate_predict_flow(cfg_file, project_cfg, tmp_path):
    invoke(cfg_file, "train", "--model", "logreg", "--n-jobs", "1")
    result = invoke(cfg_file, "evaluate", "--model", "logreg")
    report = json.loads(result.output[result.output.index("{"):])
    assert report["split"] == "val"
    assert 0.5 < report["roc_auc"] <= 1.0
    assert (tmp_path / "reports" / "eval" / "logreg_val.json").exists()

    val = pd.read_parquet(f"{project_cfg.data.processed_dir}/val.parquet")
    inp = tmp_path / "clients.csv"
    val.drop(columns=TARGET_COLUMN).reset_index().to_csv(inp, index=False)
    out = tmp_path / "scores.csv"
    result = invoke(cfg_file, "predict", "--model", "logreg", "--input", str(inp), "--output", str(out))
    scores = pd.read_csv(out, index_col="id")
    assert len(scores) == len(val)
    assert scores.index.tolist() == val.index.tolist()
    assert f"scored {len(val)} rows" in result.output


def test_tune_then_train_uses_tuned_params(cfg_file, tmp_path):
    invoke(cfg_file, "tune", "--model", "logreg", "--n-trials", "2", "--n-jobs", "1")
    best = json.loads((tmp_path / "reports" / "tuning" / "logreg_best.json").read_text())
    invoke(cfg_file, "train", "--model", "logreg", "--n-jobs", "1")
    from creditrisk.train import load_bundle
    bundle = load_bundle(tmp_path / "models" / "logreg.joblib")
    assert bundle.metadata["params"] == best["best_params"]
    assert bundle.pipeline.named_steps["model"].C == pytest.approx(best["best_params"]["C"])


def test_compare_subset(cfg_file, tmp_path):
    invoke(cfg_file, "compare", "-m", "logreg", "-s", "none", "-s", "class_weight", "--n-jobs", "1")
    summary = pd.read_csv(tmp_path / "reports" / "cv" / "cv_summary.csv")
    assert len(summary) == 2


def test_predict_without_trained_model_fails(cfg_file, tmp_path):
    inp = tmp_path / "x.csv"
    inp.write_text("a\n1\n")
    result = CliRunner().invoke(cli, ["--config", str(cfg_file), "predict", "--model", "xgboost",
                                      "--input", str(inp), "--output", str(tmp_path / "o.csv")])
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)


def test_unknown_model_rejected(cfg_file):
    result = CliRunner().invoke(cli, ["--config", str(cfg_file), "train", "--model", "svm"])
    assert result.exit_code == 2
