"""Load the raw UCI sheet into a cleaned, schema-checked DataFrame.

Cleaning decisions (see ``reports/eda/summary.md`` for the numbers behind them):

* Column names are lower-cased and ``PAY_0`` is renamed ``pay_1`` so the six
  repayment-status columns line up with ``bill_amt1..6`` / ``pay_amt1..6``
  (index 1 = September 2005, the most recent month).
* ``EDUCATION`` codes 0, 5, 6 and ``MARRIAGE`` code 0 are undocumented. They
  are folded into the documented "other" codes (4 and 3) rather than dropped,
  which keeps the 399 rows and doesn't invent categories the source never
  defined.
* Rows that are exact duplicates on every feature *and* the label are dropped.
  There are only a few dozen, but leaving them in lets an identical record
  land in both train and test.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from creditrisk.config import TARGET_COLUMN
from creditrisk.data.schema import CLEAN_SCHEMA
from creditrisk.logging_utils import get_logger

logger = get_logger(__name__)

RAW_TARGET = "default payment next month"
EDUCATION_OTHER = 4
MARRIAGE_OTHER = 3
_EDUCATION_UNDOCUMENTED = (0, 5, 6)
_MARRIAGE_UNDOCUMENTED = (0,)


def read_raw_xls(path: str | Path) -> pd.DataFrame:
    """Read the original sheet. Row 0 is a generic X1..Y header, row 1 has the names."""
    return pd.read_excel(path, header=1)


def standardise_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns to the snake_case names used everywhere downstream."""
    missing = {"ID", "PAY_0", RAW_TARGET} - set(raw.columns)
    if missing:
        raise KeyError(f"raw frame is missing expected columns: {sorted(missing)}")
    df = raw.rename(columns={"PAY_0": "PAY_1", RAW_TARGET: TARGET_COLUMN})
    df.columns = [c.lower() for c in df.columns]
    return df.set_index("id")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fold undocumented category codes and drop exact duplicate records."""
    out = df.copy()
    n_edu = int(out["education"].isin(_EDUCATION_UNDOCUMENTED).sum())
    n_mar = int(out["marriage"].isin(_MARRIAGE_UNDOCUMENTED).sum())
    out.loc[out["education"].isin(_EDUCATION_UNDOCUMENTED), "education"] = EDUCATION_OTHER
    out.loc[out["marriage"].isin(_MARRIAGE_UNDOCUMENTED), "marriage"] = MARRIAGE_OTHER

    dupes = out.duplicated(keep="first")
    out = out.loc[~dupes]
    logger.info(
        "cleaned: education->other %d, marriage->other %d, dropped %d duplicates",
        n_edu, n_mar, int(dupes.sum()),
    )
    return out


def load_clean(xls_path: str | Path, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Return the cleaned, validated dataset, using a parquet cache when available.

    Parsing the 5 MB legacy ``.xls`` takes a couple of seconds; parquet loads
    in milliseconds, which matters once CV and tuning reload data repeatedly.
    The cache is invalidated if the source file is newer than it.
    """
    xls_path = Path(xls_path)
    cache = Path(cache_dir) / "clean.parquet" if cache_dir is not None else None
    if cache is not None and cache.exists() and cache.stat().st_mtime >= xls_path.stat().st_mtime:
        logger.info("loading cached clean data from %s", cache)
        return CLEAN_SCHEMA.validate(pd.read_parquet(cache))

    df = clean(standardise_columns(read_raw_xls(xls_path)))
    df = CLEAN_SCHEMA.validate(df)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
        logger.info("cached clean data to %s", cache)
    return df
