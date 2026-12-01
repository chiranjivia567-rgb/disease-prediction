"""Preprocessing: from raw clinical inputs to a numeric model matrix.

Everything here lives *inside* the scikit-learn pipeline, so the exact same
transformations run during cross-validation, on the test set and in the API —
there is no separate "prepare the request" code path that could drift, and no
information from validation folds leaks into training.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from disease_prediction.registry import DiseaseSpec


def build_preprocessor(spec: DiseaseSpec) -> Pipeline:
    numeric = [*spec.features_of_kind("numeric"), *spec.engineered_features]
    binary = spec.features_of_kind("binary")
    categorical = spec.features_of_kind("categorical")

    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        # No "was missing" indicator on purpose: in these research
                        # datasets missingness reflects how the study collected data,
                        # not the patient. Learning it would make an empty optional
                        # field in the app shift the risk — a dataset artefact.
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if binary:
        transformers.append(("binary", SimpleImputer(strategy="most_frequent"), binary))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "one_hot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )

    steps = []
    if spec.engineer is not None:
        steps.append(("engineer", FunctionTransformer(spec.engineer, validate=False)))
    steps.append(("columns", ColumnTransformer(transformers, remainder="drop")))
    return Pipeline(steps)


def build_pipeline(spec: DiseaseSpec, estimator) -> Pipeline:
    """Full pipeline: feature engineering -> preprocessing -> estimator."""
    return Pipeline([("preprocess", build_preprocessor(spec)), ("model", estimator)])
