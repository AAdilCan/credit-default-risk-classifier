"""First look at the raw UCI credit default data.

Reads the raw .xls directly (no cleaning yet), prints the facts that shape the
data layer, and writes figures plus a short markdown summary to reports/eda/.

    PYTHONPATH=src python scripts/explore_data.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from creditrisk.config import Config  # noqa: E402
from creditrisk.data.download import download_dataset  # noqa: E402
from creditrisk.logging_utils import get_logger, setup_logging  # noqa: E402

logger = get_logger("explore")

RAW_TARGET = "default payment next month"
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
# Codes the UCI documentation actually defines.
DOCUMENTED = {"SEX": {1, 2}, "EDUCATION": {1, 2, 3, 4}, "MARRIAGE": {1, 2, 3}}


def load_raw(path: Path) -> pd.DataFrame:
    # Row 0 of the sheet is a generic X1..X23/Y header; real names are on row 1.
    return pd.read_excel(path, header=1).set_index("ID")


def default_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        df.groupby(col)[RAW_TARGET]
        .agg(n="size", default_rate="mean")
        .reset_index()
    )


def plot_class_balance(df: pd.DataFrame, out: Path) -> None:
    counts = df[RAW_TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bars = ax.bar(["no default", "default"], counts.values, color=["#4C72B0", "#C44E52"])
    for bar, n in zip(bars, counts.values):
        ax.annotate(f"{n:,}\n({n / len(df):.1%})", (bar.get_x() + bar.get_width() / 2, n),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("clients")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title("Target balance")
    fig.tight_layout()
    fig.savefig(out / "class_balance.png", dpi=120)
    plt.close(fig)


def plot_repayment_status(df: pd.DataFrame, out: Path) -> None:
    rates = default_rate_by(df, "PAY_0")
    fig, ax1 = plt.subplots(figsize=(7, 3.8))
    ax1.bar(rates["PAY_0"].astype(str), rates["n"], color="#BBBBBB")
    ax1.set_xlabel("PAY_0 (most recent repayment status)")
    ax1.set_ylabel("clients")
    ax2 = ax1.twinx()
    ax2.plot(rates["PAY_0"].astype(str), rates["default_rate"], "o-", color="#C44E52")
    ax2.set_ylabel("default rate", color="#C44E52")
    ax2.set_ylim(0, 1)
    ax1.set_title("Default rate by most recent repayment status")
    fig.tight_layout()
    fig.savefig(out / "default_rate_by_pay0.png", dpi=120)
    plt.close(fig)


def plot_categoricals(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col in zip(axes, ["SEX", "EDUCATION", "MARRIAGE"]):
        rates = default_rate_by(df, col)
        colors = ["#4C72B0" if v in DOCUMENTED[col] else "#DD8452" for v in rates[col]]
        ax.bar(rates[col].astype(str), rates["default_rate"], color=colors)
        for x, (rate, n) in enumerate(zip(rates["default_rate"], rates["n"])):
            ax.annotate(f"n={n}", (x, rate), ha="center", va="bottom", fontsize=7)
        ax.set_title(col)
        ax.set_ylim(0, 0.45)
    axes[0].set_ylabel("default rate")
    fig.suptitle("Default rate by code (orange = code not in UCI documentation)")
    fig.tight_layout()
    fig.savefig(out / "default_rate_by_categorical.png", dpi=120)
    plt.close(fig)


def plot_limit_and_age(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, sub in df.groupby(RAW_TARGET):
        axes[0].hist(np.log10(sub["LIMIT_BAL"]), bins=40, alpha=0.6, density=True,
                     label="default" if label else "no default")
    axes[0].set_xlabel("log10(LIMIT_BAL, NT$)")
    axes[0].set_ylabel("density")
    axes[0].legend()
    axes[0].set_title("Credit limit by outcome")

    bands = pd.cut(df["AGE"], bins=[20, 25, 30, 35, 40, 45, 50, 60, 80], right=False)
    age_rates = df.groupby(bands, observed=True)[RAW_TARGET].mean()
    axes[1].bar([str(b) for b in age_rates.index], age_rates.values, color="#4C72B0")
    axes[1].set_ylabel("default rate")
    axes[1].set_title("Default rate by age band")
    axes[1].tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out / "limit_and_age.png", dpi=120)
    plt.close(fig)


def plot_correlations(df: pd.DataFrame, out: Path) -> None:
    cols = ["LIMIT_BAL", "AGE", *PAY_STATUS, *BILL, *PAY_AMT, RAW_TARGET]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Spearman correlation (raw features)")
    fig.tight_layout()
    fig.savefig(out / "spearman_correlation.png", dpi=120)
    plt.close(fig)


def summarise(df: pd.DataFrame) -> dict:
    target_rate = float(df[RAW_TARGET].mean())
    undocumented = {
        col: {str(k): int(v) for k, v in df.loc[~df[col].isin(allowed), col].value_counts().items()}
        for col, allowed in DOCUMENTED.items()
    }
    corr_with_target = (
        df.drop(columns=RAW_TARGET).corrwith(df[RAW_TARGET], method="spearman")
        .abs().sort_values(ascending=False)
    )
    return {
        "rows": int(len(df)),
        "features": int(df.shape[1] - 1),
        "default_rate": round(target_rate, 4),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows_excluding_id": int(df.duplicated().sum()),
        "undocumented_codes": undocumented,
        "pay_status_values": sorted(int(v) for v in np.unique(df[PAY_STATUS].values)),
        "negative_bill_rows": {c: int((df[c] < 0).sum()) for c in BILL},
        "zero_activity_rows": int(((df[BILL] == 0).all(axis=1) & (df[PAY_AMT] == 0).all(axis=1)).sum()),
        "top_spearman_with_target": {k: round(float(v), 3) for k, v in corr_with_target.head(8).items()},
    }


def write_markdown(summary: dict, out: Path) -> None:
    lines = [
        "# EDA summary (raw data)",
        "",
        f"- Rows: {summary['rows']:,}, raw features: {summary['features']}",
        f"- Default rate: {summary['default_rate']:.2%} (imbalanced ~3.5:1)",
        f"- Missing values: {summary['missing_values']}",
        f"- Duplicate rows (ignoring ID): {summary['duplicate_rows_excluding_id']}",
        f"- Clients with no bills and no payments in 6 months: {summary['zero_activity_rows']}",
        f"- Repayment status values seen: {summary['pay_status_values']}",
        "",
        "## Undocumented category codes",
        "",
        "| column | code: count |",
        "|---|---|",
    ]
    for col, codes in summary["undocumented_codes"].items():
        lines.append(f"| {col} | {', '.join(f'{k}: {v}' for k, v in codes.items()) or '-'} |")
    lines += [
        "",
        "## Strongest monotonic association with the target (|Spearman|)",
        "",
        "| feature | abs rho |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary["top_spearman_with_target"].items()],
        "",
        "## Figures",
        "",
        "- `class_balance.png`",
        "- `default_rate_by_pay0.png`",
        "- `default_rate_by_categorical.png`",
        "- `limit_and_age.png`",
        "- `spearman_correlation.png`",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory analysis of the raw dataset")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = Config.from_yaml(args.config)
    out = Path(cfg.output.reports_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    df = load_raw(download_dataset(cfg.data))
    logger.info("loaded %d rows x %d columns", *df.shape)

    plot_class_balance(df, out)
    plot_repayment_status(df, out)
    plot_categoricals(df, out)
    plot_limit_and_age(df, out)
    plot_correlations(df, out)

    summary = summarise(df)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, out)
    logger.info("wrote EDA report to %s", out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
