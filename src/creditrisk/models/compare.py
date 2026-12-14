"""Cross-validated comparison of every model x imbalance-strategy pair.

Runs stratified K-fold CV on the **train split only** and records, per fold:

* ranking quality — ROC-AUC, PR-AUC
* probability quality — Brier score, log loss
* ``cost_bayes`` — per-client cost at the threshold that would be optimal if
  the probabilities were calibrated (``C_fp / (C_fp + C_fn)``, 1/6 here)

Out-of-fold predictions are also pooled per configuration to find each one's
best achievable cost (``cost_tuned``). That threshold is chosen on the same
OOF scores it is scored on, so it is optimistic, but equally optimistic for
every configuration. The gap between ``cost_bayes`` and ``cost_tuned`` shows
how much a configuration depends on threshold tuning to be usable.

    python -m creditrisk.models.compare --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from creditrisk.config import Config, CostConfig
from creditrisk.data.split import load_splits
from creditrisk.evaluation.metrics import (
    approve_all_cost,
    expected_cost,
    min_cost_threshold,
    probability_metrics,
)
from creditrisk.logging_utils import get_logger, setup_logging
from creditrisk.models.zoo import MODEL_SPECS, STRATEGIES, Strategy, build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)


@dataclass(frozen=True)
class FoldResult:
    model: str
    strategy: str
    fold: int
    roc_auc: float
    pr_auc: float
    brier: float
    log_loss: float
    cost_bayes: float
    fit_seconds: float


@dataclass
class ConfigResult:
    """All folds of one configuration plus its pooled out-of-fold scores."""

    folds: list[FoldResult]
    oof_proba: np.ndarray


def cross_validate_config(
    model: str,
    strategy: Strategy,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    cost: CostConfig,
    seed: int,
    n_jobs: int = -1,
) -> ConfigResult:
    """Fit ``model`` + ``strategy`` on each training fold and score the held-out fold."""
    oof = np.full(len(y), np.nan)
    folds: list[FoldResult] = []
    for i, (tr, va) in enumerate(cv.split(X, y)):
        y_tr = y.iloc[tr]
        # Class weight is derived from the training fold, not the full train
        # split, so nothing about the held-out fold influences the fit.
        pipe = build_model(model, strategy, y_tr.to_numpy(), seed=seed, n_jobs=n_jobs)
        start = time.perf_counter()
        pipe.fit(X.iloc[tr], y_tr)
        elapsed = time.perf_counter() - start

        proba = pipe.predict_proba(X.iloc[va])[:, 1]
        oof[va] = proba
        y_va = y.iloc[va].to_numpy()
        folds.append(
            FoldResult(
                model=model,
                strategy=strategy,
                fold=i,
                **probability_metrics(y_va, proba),
                cost_bayes=expected_cost(y_va, proba, cost.bayes_threshold, cost),
                fit_seconds=elapsed,
            )
        )
    if np.isnan(oof).any():
        raise RuntimeError("CV splitter did not cover every row exactly once")
    return ConfigResult(folds=folds, oof_proba=oof)


def run_comparison(
    X: pd.DataFrame,
    y: pd.Series,
    cost: CostConfig,
    models: Sequence[str],
    strategies: Sequence[Strategy],
    n_folds: int,
    seed: int,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Cross-validate every ``(model, strategy)`` pair.

    Returns per-fold results and the OOF probabilities keyed by configuration.
    The same fold assignment is reused for every configuration so differences
    between them are paired, not confounded with fold noise.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows: list[dict[str, object]] = []
    oof: dict[tuple[str, str], np.ndarray] = {}
    for model in models:
        for strategy in strategies:
            result = cross_validate_config(model, strategy, X, y, cv, cost, seed, n_jobs)
            rows.extend(asdict(f) for f in result.folds)
            oof[(model, strategy)] = result.oof_proba
            fold_df = pd.DataFrame([asdict(f) for f in result.folds])
            logger.info(
                "%-13s %-12s auc=%.4f±%.4f brier=%.4f cost@bayes=%.4f (%.1fs/fold)",
                model, strategy, fold_df.roc_auc.mean(), fold_df.roc_auc.std(),
                fold_df.brier.mean(), fold_df.cost_bayes.mean(), fold_df.fit_seconds.mean(),
            )
    return pd.DataFrame(rows), oof


def summarise(
    folds: pd.DataFrame,
    oof: dict[tuple[str, str], np.ndarray],
    y: pd.Series,
    cost: CostConfig,
) -> pd.DataFrame:
    """Aggregate per-fold results to mean/std and add the OOF tuned-threshold cost."""
    metrics = ["roc_auc", "pr_auc", "brier", "log_loss", "cost_bayes", "fit_seconds"]
    grouped = folds.groupby(["model", "strategy"], sort=False)[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))

    baseline = approve_all_cost(y.to_numpy(), cost)
    tuned = {
        key: min_cost_threshold(y.to_numpy(), proba, cost) for key, proba in oof.items()
    }
    summary["cost_tuned"] = [tuned[k].cost for k in summary.index]
    summary["threshold_tuned"] = [tuned[k].threshold for k in summary.index]
    summary["cost_ratio_tuned"] = summary["cost_tuned"] / baseline
    summary = summary.join(paired_auc_delta(folds))
    return summary.sort_values("roc_auc_mean", ascending=False)


def paired_auc_delta(folds: pd.DataFrame, reference: str = "none") -> pd.DataFrame:
    """Per-fold ROC-AUC difference of each strategy against ``reference``, same model.

    Folds are shared across configurations, so the per-fold difference removes
    the fold-to-fold variance (std ~0.01 here) that dwarfs most strategy
    effects. Returns mean and std of the delta; NaN where the reference
    strategy was not run.
    """
    auc = folds.pivot_table(index=["model", "fold"], columns="strategy", values="roc_auc")
    if reference not in auc.columns:
        idx = pd.MultiIndex.from_frame(folds[["model", "strategy"]].drop_duplicates())
        return pd.DataFrame({"auc_delta_mean": np.nan, "auc_delta_std": np.nan}, index=idx)
    delta = auc.sub(auc[reference], axis=0).stack().rename("delta").reset_index()
    grouped = delta.groupby(["model", "strategy"])["delta"]
    return pd.DataFrame({"auc_delta_mean": grouped.mean(), "auc_delta_std": grouped.std()})


def plot_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Side-by-side ROC-AUC, Brier and cost panels for every configuration."""
    labels = [f"{m}\n{s}" for m, s in summary.index]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    panels = [
        ("roc_auc", "ROC-AUC (higher is better)"),
        ("brier", "Brier score (lower is better)"),
        ("cost_bayes", "Cost per client (lower is better)"),
    ]
    for ax, (metric, title) in zip(axes, panels):
        ax.bar(x, summary[f"{metric}_mean"], yerr=summary[f"{metric}_std"],
               color="#4C72B0", capsize=3, label="Bayes threshold" if metric == "cost_bayes" else None)
        if metric == "cost_bayes":
            ax.scatter(x, summary["cost_tuned"], color="#DD8452", zorder=3, label="tuned threshold (OOF)")
            ax.legend(loc="upper right", fontsize=8)
        lo = (summary[f"{metric}_mean"] - summary[f"{metric}_std"]).min()
        hi = (summary[f"{metric}_mean"] + summary[f"{metric}_std"]).max()
        if metric == "cost_bayes":
            lo = min(lo, summary["cost_tuned"].min())
        pad = (hi - lo) * 0.15
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("5-fold CV on the train split: model x imbalance strategy")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt_delta(mean: float, std: float, strategy: str) -> str:
    if strategy == "none":
        return "—"
    if np.isnan(mean):
        return "n/a"
    return f"{mean:+.4f} ± {std:.4f}"


def to_markdown(summary: pd.DataFrame) -> str:
    """Render the summary as a compact markdown table."""
    lines = [
        "| model | strategy | ROC-AUC | Δ AUC vs none (paired) | PR-AUC | Brier | log loss "
        "| cost @ 1/6 | cost tuned | cost / approve-all | thr tuned | fit s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (model, strategy), r in summary.iterrows():
        lines.append(
            f"| {model} | {strategy} "
            f"| {r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f} "
            f"| {_fmt_delta(r.auc_delta_mean, r.auc_delta_std, strategy)} "
            f"| {r.pr_auc_mean:.4f} ± {r.pr_auc_std:.4f} "
            f"| {r.brier_mean:.4f} | {r.log_loss_mean:.4f} "
            f"| {r.cost_bayes_mean:.4f} | {r.cost_tuned:.4f} | {r.cost_ratio_tuned:.3f} "
            f"| {r.threshold_tuned:.3f} "
            f"| {r.fit_seconds_mean:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_and_save(
    cfg: Config,
    models: Sequence[str] = tuple(MODEL_SPECS),
    strategies: Sequence[Strategy] = STRATEGIES,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Run the comparison on the train split and write CSV/markdown/plot to reports/cv."""
    X, y = load_splits(cfg.data.processed_dir).xy("train")
    logger.info("comparing on %d train rows, %d folds", len(X), cfg.tuning.cv_folds)
    folds, oof = run_comparison(
        X, y, cfg.cost, models, strategies, cfg.tuning.cv_folds, cfg.seed, n_jobs
    )
    summary = summarise(folds, oof, y, cfg.cost)

    out_dir = Path(cfg.output.reports_dir) / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out_dir / "cv_folds.csv", index=False)
    summary.to_csv(out_dir / "cv_summary.csv")
    (out_dir / "cv_summary.md").write_text(to_markdown(summary))
    plot_comparison(summary, out_dir / "cv_comparison.png")
    logger.info("wrote CV results to %s", out_dir)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CV comparison of models x imbalance strategies")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    setup_logging()
    run_and_save(Config.from_yaml(args.config), args.models, args.strategies, args.n_jobs)


if __name__ == "__main__":
    main()
