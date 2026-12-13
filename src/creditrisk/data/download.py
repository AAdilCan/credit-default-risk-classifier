"""Download and verify the UCI "default of credit card clients" dataset.

The archive is ~5.5 MB and contains a single legacy ``.xls`` file. It is
fetched once into ``data/raw`` and checked against a pinned SHA-256 so a
silently changed upstream file cannot shift the results.

Usage::

    python -m creditrisk.data.download --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from creditrisk.config import Config, DataConfig
from creditrisk.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)

RAW_XLS_NAME = "default of credit card clients.xls"
_CHUNK = 1 << 16


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file does not match its pinned hash."""


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``, streamed in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str | None) -> None:
    """Raise :class:`ChecksumMismatchError` if ``path`` does not hash to ``expected``.

    ``expected=None`` skips the check but logs the actual digest so it can be
    pinned in the config.
    """
    actual = sha256_of(path)
    if expected is None:
        logger.warning("no checksum pinned for %s (sha256=%s)", path.name, actual)
        return
    if actual.lower() != expected.lower():
        raise ChecksumMismatchError(
            f"{path.name}: expected sha256 {expected}, got {actual}"
        )
    logger.info("checksum ok for %s", path.name)


def extract_xls(archive: Path, dest_dir: Path) -> Path:
    """Extract the single ``.xls`` member of ``archive`` into ``dest_dir``."""
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".xls")]
        if len(members) != 1:
            raise ValueError(f"expected exactly one .xls in {archive.name}, found {members}")
        member = members[0]
        target = dest_dir / Path(member).name
        # Write via a stream copy rather than zf.extract so a member path
        # containing directories or ".." can never escape dest_dir.
        with zf.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return target


def download_dataset(cfg: DataConfig, force: bool = False) -> Path:
    """Ensure the raw ``.xls`` exists under ``cfg.raw_dir`` and return its path."""
    raw_dir = Path(cfg.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    xls_path = raw_dir / RAW_XLS_NAME
    if xls_path.exists() and not force:
        logger.info("raw data already present at %s", xls_path)
        return xls_path

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dataset.zip"
        logger.info("downloading %s", cfg.url)
        with urllib.request.urlopen(cfg.url, timeout=60) as resp, open(archive, "wb") as fh:
            shutil.copyfileobj(resp, fh, _CHUNK)
        verify_checksum(archive, cfg.sha256)
        extracted = extract_xls(archive, raw_dir)

    logger.info("wrote %s (%.1f MB)", extracted, extracted.stat().st_size / 1e6)
    return extracted


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = Config.from_yaml(args.config)
    download_dataset(cfg.data, force=args.force)


if __name__ == "__main__":
    main()
