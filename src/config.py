"""Central configuration loader.

Reads ``config/config.yaml`` and ``config/severity_thresholds.yaml``, loads an optional
``.env`` file, and applies environment-variable overrides. Every other module gets its
settings from :func:`get_config` so values are not scattered through the code base.
"""
from __future__ import annotations

import copy
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_FILE = CONFIG_DIR / "config.yaml"
SEVERITY_FILE = CONFIG_DIR / "severity_thresholds.yaml"

log = logging.getLogger(__name__)

# env var -> (config path, type)
ENV_OVERRIDES = {
    "CAMERA_INDEX": (("inference", "camera_index"), int),
    "CONFIDENCE_THRESHOLD": (("inference", "confidence_threshold"), float),
    "DATASET_DIR": (("paths", "dataset_dir"), str),
    "TFLITE_MODEL": (("paths", "tflite_model"), str),
    "DATABASE_PATH": (("paths", "database"), str),
    "SCAN_IMAGES_DIR": (("paths", "scan_images_dir"), str),
    "HOST": (("server", "host"), str),
    "PORT": (("server", "port"), int),
    "NOTIFICATIONS_ENABLED": (("notifications", "enabled"), lambda v: v.strip().lower() in {"1", "true", "yes", "on"}),
    "NOTIFICATION_BACKEND": (("notifications", "backend"), str),
    "NUM_THREADS": (("inference", "num_threads"), int),
}


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file missing: {path}")
    with open(path, encoding="utf-8-sig") as fh:
        return yaml.safe_load(fh) or {}


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    load_dotenv()
    cfg = _read_yaml(CONFIG_FILE)
    cfg["severity"] = _read_yaml(SEVERITY_FILE) if SEVERITY_FILE.is_file() else {}
    for env, ((section, key), cast) in ENV_OVERRIDES.items():
        raw = os.environ.get(env)
        if raw is None or raw == "":
            continue
        try:
            cfg.setdefault(section, {})[key] = cast(raw)
        except ValueError:
            log.error("Ignoring invalid value %r for environment variable %s", raw, env)
    return cfg


def config_copy() -> dict[str, Any]:
    return copy.deepcopy(get_config())


def path(key: str) -> Path:
    """Absolute path for an entry of the ``paths`` section."""
    return resolve_path(get_config()["paths"][key])


def reload() -> dict[str, Any]:
    get_config.cache_clear()
    return get_config()


def set_confidence_threshold(value: float) -> None:
    """Persist a validation-selected confidence threshold into config.yaml (comment-preserving)."""
    text = CONFIG_FILE.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("confidence_threshold:"):
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f"{indent}confidence_threshold: {value:.4f}"
            break
    else:
        raise KeyError("confidence_threshold not found in config.yaml")
    for j, line in enumerate(lines):  # a validation-selected value replaces any manual override
        if line.strip().startswith("confidence_threshold_source:"):
            indent = line[: len(line) - len(line.lstrip())]
            lines[j] = f"{indent}confidence_threshold_source: validation"
    CONFIG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reload()
