"""Filesystem locations and runtime settings.

Every path can be overridden with an environment variable so the same code runs
from a source checkout, inside Docker, or as an installed package:

========================  ===========================  =====================
Variable                  Meaning                      Default
========================  ===========================  =====================
``DP_HOME``               project root                 repo root or cwd
``DP_DATA_DIR``           raw datasets                 ``$DP_HOME/data/raw``
``DP_MODELS_DIR``         trained model bundles        ``$DP_HOME/models``
``DP_REPORTS_DIR``        metrics, figures, cards      ``$DP_HOME/reports``
``DP_CORS_ORIGINS``       comma-separated origins      ``*``
``DP_LOG_LEVEL``          logging level                ``INFO``
========================  ===========================  =====================
"""

from __future__ import annotations

import logging
import os
from pathlib import Path


def _default_home() -> Path:
    # In a source checkout (editable install) the repo root is two levels above
    # this package. Installed elsewhere (e.g. site-packages) fall back to cwd.
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").exists():
        return repo_root
    return Path.cwd()


def project_home() -> Path:
    return Path(os.environ.get("DP_HOME", _default_home())).resolve()


def data_dir() -> Path:
    return Path(os.environ.get("DP_DATA_DIR", project_home() / "data" / "raw")).resolve()


def models_dir() -> Path:
    return Path(os.environ.get("DP_MODELS_DIR", project_home() / "models")).resolve()


def reports_dir() -> Path:
    return Path(os.environ.get("DP_REPORTS_DIR", project_home() / "reports")).resolve()


def cors_origins() -> list[str]:
    raw = os.environ.get("DP_CORS_ORIGINS", "*")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=(level or os.environ.get("DP_LOG_LEVEL", "INFO")).upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
