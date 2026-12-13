"""Logging setup shared by scripts and the CLI."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def setup_logging(level: int | str = logging.INFO) -> None:
    """Configure the root logger once, writing to stderr.

    Calling it again only updates the level, so importing modules that call
    it defensively does not stack duplicate handlers.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, "_creditrisk", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        handler._creditrisk = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    # Third-party libraries that are chatty at INFO.
    for noisy in ("matplotlib", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
