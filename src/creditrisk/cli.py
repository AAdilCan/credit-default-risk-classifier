"""Command-line entry point: ``creditrisk <command>``.

Typical flow::

    creditrisk prepare
    creditrisk compare
    creditrisk tune --model lightgbm
    creditrisk train --model lightgbm
    creditrisk evaluate --model lightgbm --split val
    creditrisk predict --model lightgbm --input clients.csv --output scores.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import pandas as pd

from creditrisk.config import Config
from creditrisk.logging_utils import get_logger, setup_logging
from creditrisk.models.zoo import MODEL_SPECS, STRATEGIES

logger = get_logger(__name__)

MODEL_CHOICE = click.Choice(sorted(MODEL_SPECS))


@click.group()
@click.option("--config", "config_path", default="configs/default.yaml", show_default=True,
              type=click.Path(exists=True, dir_okay=False), help="YAML run configuration.")
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
@click.pass_context
def cli(ctx: click.Context, config_path: str, verbose: bool) -> None:
    """Credit default risk: data prep, model comparison, tuning, training and scoring."""
    setup_logging("DEBUG" if verbose else "INFO")
    ctx.obj = Config.from_yaml(config_path)


@cli.command()
@click.pass_obj
def prepare(cfg: Config) -> None:
    """Download, clean, validate and split the dataset."""
    from creditrisk.data.split import prepare as run_prepare

    run_prepare(cfg)


@cli.command()
@click.option("--models", "-m", multiple=True, type=MODEL_CHOICE, help="Default: all.")
@click.option("--strategies", "-s", multiple=True, type=click.Choice(STRATEGIES), help="Default: all.")
@click.option("--n-jobs", default=-1, show_default=True)
@click.pass_obj
def compare(cfg: Config, models: tuple[str, ...], strategies: tuple[str, ...], n_jobs: int) -> None:
    """Cross-validate model x imbalance-strategy combinations on the train split."""
    from creditrisk.models.compare import run_and_save

    run_and_save(cfg, models or tuple(MODEL_SPECS), strategies or STRATEGIES, n_jobs)


@cli.command()
@click.option("--model", required=True, type=click.Choice(["xgboost", "lightgbm", "logreg"]))
@click.option("--n-trials", type=int, help="Override tuning.n_trials.")
@click.option("--n-jobs", default=-1, show_default=True)
@click.pass_obj
def tune(cfg: Config, model: str, n_trials: int | None, n_jobs: int) -> None:
    """Optuna search for MODEL on the train split."""
    from creditrisk.models.tuning import run_tuning

    if n_trials is not None:
        cfg.tuning.n_trials = n_trials
    result = run_tuning(cfg, model, n_jobs)
    click.echo(result.to_json())


@cli.command()
@click.option("--model", required=True, type=MODEL_CHOICE)
@click.option("--params-file", type=click.Path(exists=True, dir_okay=False),
              help="JSON with best_params. Default: reports/tuning/<model>_best.json if present.")
@click.option("--default-params", is_flag=True, help="Ignore tuning results.")
@click.option("--n-jobs", default=-1, show_default=True)
@click.pass_obj
def train(cfg: Config, model: str, params_file: str | None, default_params: bool, n_jobs: int) -> None:
    """Fit MODEL on the train split and save the bundle to models/."""
    from creditrisk.train import bundle_path, resolve_params, save_bundle, train_final

    params = {} if default_params else resolve_params(cfg, model, params_file)
    bundle = train_final(cfg, model, params, n_jobs=n_jobs)
    path = save_bundle(bundle, bundle_path(cfg, model))
    click.echo(f"saved {path}")


@cli.command()
@click.option("--model", required=True, type=MODEL_CHOICE)
@click.option("--split", type=click.Choice(["val", "test"]), default="val", show_default=True)
@click.pass_obj
def evaluate(cfg: Config, model: str, split: str) -> None:
    """Score a saved bundle on the validation (default) or test split."""
    from creditrisk.data.split import load_splits
    from creditrisk.evaluation.metrics import approve_all_cost, expected_cost, probability_metrics
    from creditrisk.train import bundle_path, load_bundle

    if split == "test":
        logger.warning("scoring on the TEST split: only do this once, for final numbers")
    bundle = load_bundle(bundle_path(cfg, model))
    X, y = load_splits(cfg.data.processed_dir).xy(split)
    proba = bundle.predict_proba(X)
    y_np = y.to_numpy()
    report = {
        "model": model,
        "split": split,
        "rows": int(len(y)),
        **probability_metrics(y_np, proba),
        "threshold": bundle.threshold,
        "cost": expected_cost(y_np, proba, bundle.threshold, cfg.cost),
        "cost_approve_all": approve_all_cost(y_np, cfg.cost),
    }
    out = Path(cfg.output.reports_dir) / "eval" / f"{model}_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    click.echo(json.dumps(report, indent=2))


@cli.command()
@click.option("--model", required=True, type=MODEL_CHOICE)
@click.option("--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False),
              help="CSV with the cleaned feature columns (optional `id` column).")
@click.option("--output", "output_path", required=True, type=click.Path(dir_okay=False))
@click.pass_obj
def predict(cfg: Config, model: str, input_path: str, output_path: str) -> None:
    """Score clients in a CSV and write default probabilities and flags."""
    from creditrisk.train import bundle_path, load_bundle

    bundle = load_bundle(bundle_path(cfg, model))
    frame = pd.read_csv(input_path)
    if "id" in frame.columns:
        frame = frame.set_index("id")
    scores = bundle.predict(frame)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path)
    click.echo(f"scored {len(scores)} rows ({int(scores['flag'].sum())} flagged) -> {output_path}")


if __name__ == "__main__":
    cli()
