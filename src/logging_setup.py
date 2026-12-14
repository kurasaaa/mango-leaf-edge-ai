"""Logging configuration: human-readable console + rotating file with full tracebacks."""
from __future__ import annotations

import logging
import logging.handlers
import os

from . import config

_CONFIGURED = False


def setup_logging(name: str = "mango", level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        logs_dir = config.path("logs_dir")
        logs_dir.mkdir(parents=True, exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
        root = logging.getLogger()
        root.setLevel(level)
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
        fh = logging.handlers.RotatingFileHandler(
            logs_dir / f"{name}.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
        _CONFIGURED = True
    return logging.getLogger(name)
