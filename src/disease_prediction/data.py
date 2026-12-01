"""Dataset download, loading and validation."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from disease_prediction import config
from disease_prediction.registry import TARGET, DiseaseSpec

log = logging.getLogger(__name__)

USER_AGENT = "disease-prediction/1.0 (+https://github.com/chiranjivia567-rgb/disease-prediction)"


def fetch(url: str, sha256: str | None = None, timeout: float = 60.0) -> bytes:
    """Download ``url`` and (optionally) verify its SHA-256 checksum."""
    log.info("Downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URLs
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if sha256 and digest != sha256:
        raise ValueError(
            f"Checksum mismatch for {url}: expected {sha256}, got {digest}. "
            "The upstream file changed — inspect it before updating the checksum."
        )
    return content


def download(spec: DiseaseSpec, data_dir: Path | None = None) -> Path | None:
    """Download the raw data for ``spec`` into ``data_dir``. Returns the file path."""
    if spec.downloader is None:
        log.info("%s: data ships with scikit-learn, nothing to download", spec.id)
        return None
    target_dir = data_dir or config.data_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = spec.downloader(target_dir)
    log.info("%s: saved %s", spec.id, path)
    return path


def load_dataset(spec: DiseaseSpec, data_dir: Path | None = None) -> pd.DataFrame:
    """Load a dataset as a frame of feature columns plus a binary ``target`` column."""
    target_dir = data_dir or config.data_dir()
    df = spec.loader(target_dir)
    validate_frame(spec, df)
    X = df[spec.feature_names].astype(float)
    return X.assign(**{TARGET: df[TARGET].astype(int)})


def validate_frame(spec: DiseaseSpec, df: pd.DataFrame) -> None:
    missing = [c for c in [*spec.feature_names, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{spec.id}: dataset is missing columns {missing}")
    labels = set(np.unique(df[TARGET]))
    if labels != {0, 1}:
        raise ValueError(f"{spec.id}: target must be binary 0/1, found {sorted(labels)}")
    for feature in spec.features:
        col = df[feature.name].dropna()
        if feature.kind in ("binary", "categorical"):
            unknown = set(col.astype(int)) - set(feature.options or {})
            if unknown:
                raise ValueError(
                    f"{spec.id}: feature '{feature.name}' has undocumented values {sorted(unknown)}"
                )
        else:
            # The API rejects values outside [min, max]; the training data must fit too.
            lo = feature.min if feature.min is not None else -np.inf
            hi = feature.max if feature.max is not None else np.inf
            outside = int(((col < lo) | (col > hi)).sum())
            if outside:
                raise ValueError(
                    f"{spec.id}: {outside} values of '{feature.name}' fall outside the "
                    f"declared range [{feature.min}, {feature.max}]"
                )


def describe(df: pd.DataFrame) -> dict:
    """Small summary used in logs and model cards."""
    return {
        "rows": int(len(df)),
        "features": int(df.shape[1] - 1),
        "positive_rate": round(float(df[TARGET].mean()), 4),
        "missing_cells": int(df.drop(columns=TARGET).isna().sum().sum()),
    }
