"""Candidate classifiers and their hyper-parameter search spaces.

The four families required by the brief — Logistic Regression, SVM, Random
Forest and XGBoost — are tuned with randomised search and compared on equal
footing (same folds, same metric). If XGBoost cannot be imported (for example
the OpenMP runtime is missing on macOS) scikit-learn's histogram gradient
boosting is used in its place, so the project still runs everywhere.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    name: str
    display_name: str
    estimator: Any
    params: dict[str, Any]  # keys are estimator params; prefixed with "model__" by the trainer


def _xgboost_candidate(random_state: int) -> Candidate:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # ImportError, or XGBoostError when libomp is missing
        log.warning("XGBoost unavailable (%s); using HistGradientBoosting instead", exc)
        return Candidate(
            name="gradient_boosting",
            display_name="Gradient Boosting",
            estimator=HistGradientBoostingClassifier(random_state=random_state),
            params={
                "learning_rate": loguniform(0.01, 0.3),
                "max_iter": randint(100, 500),
                "max_depth": [None, 2, 3, 4, 5],
                "min_samples_leaf": randint(5, 40),
                "l2_regularization": loguniform(1e-3, 10),
                "class_weight": [None, "balanced"],
            },
        )
    return Candidate(
        name="xgboost",
        display_name="XGBoost",
        estimator=XGBClassifier(
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,  # parallelism happens across CV fits instead
            random_state=random_state,
        ),
        params={
            "n_estimators": randint(100, 600),
            "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(2, 7),
            "min_child_weight": randint(1, 10),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(1e-2, 10),
            "gamma": uniform(0, 2),
        },
    )


def candidate_models(random_state: int = 42) -> dict[str, Candidate]:
    candidates = [
        Candidate(
            name="logistic_regression",
            display_name="Logistic Regression",
            estimator=LogisticRegression(max_iter=5000),
            params={
                "C": loguniform(1e-3, 1e2),
                "class_weight": [None, "balanced"],
            },
        ),
        Candidate(
            name="svm",
            display_name="SVM (RBF kernel)",
            # SVMs output margins, not probabilities. Platt scaling (a sigmoid fitted
            # with internal cross-validation) turns them into calibrated probabilities.
            estimator=CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=random_state),
                method="sigmoid",
                ensemble=False,
                cv=5,
            ),
            params={
                "estimator__C": loguniform(1e-2, 1e2),
                "estimator__gamma": loguniform(1e-4, 1e0),
                "estimator__class_weight": [None, "balanced"],
            },
        ),
        Candidate(
            name="random_forest",
            display_name="Random Forest",
            estimator=RandomForestClassifier(n_jobs=1, random_state=random_state),
            params={
                "n_estimators": randint(200, 600),
                "max_depth": [None, 3, 4, 5, 6, 8, 10],
                "min_samples_leaf": randint(1, 10),
                "max_features": ["sqrt", "log2", 0.5],
                "class_weight": [None, "balanced", "balanced_subsample"],
            },
        ),
        _xgboost_candidate(random_state),
    ]
    return {c.name: c for c in candidates}
