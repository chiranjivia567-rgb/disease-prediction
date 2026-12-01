"""Shared fixtures: train small, fast models once per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from disease_prediction.training import TrainConfig, train_all

FAST = TrainConfig(
    n_iter=2,
    cv_folds=3,
    models=("logistic_regression", "random_forest"),
    n_bootstrap=50,
    importance_repeats=2,
    n_jobs=1,
)


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("artifacts")
    models, reports = root / "models", root / "reports"
    results = train_all(FAST, models_dir=models, reports_dir=reports)
    return {"models": models, "reports": reports, "results": results}


@pytest.fixture(scope="session")
def store(artifacts):
    from disease_prediction.inference import ModelStore

    return ModelStore(artifacts["models"])


@pytest.fixture(scope="session")
def client(artifacts):
    from fastapi.testclient import TestClient

    from disease_prediction.api.app import create_app

    with TestClient(create_app(artifacts["models"])) as c:
        yield c
