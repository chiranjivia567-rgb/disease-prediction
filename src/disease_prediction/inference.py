"""Loading trained bundles and making explained predictions.

Security note: model bundles are joblib (pickle) files. Only load bundles you
trained yourself or obtained from a source you trust — unpickling executes code.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from disease_prediction import DISCLAIMER, config

log = logging.getLogger(__name__)

# Probability bands shown to users, independent of the yes/no decision threshold.
RISK_BANDS = ((0.30, "low"), (0.60, "moderate"), (1.01, "high"))
MAX_BATCH = 1000


class ValidationError(ValueError):
    """Raised when an input record does not match the model's feature schema."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def risk_level(probability: float) -> str:
    for upper, name in RISK_BANDS:
        if probability < upper:
            return name
    return RISK_BANDS[-1][1]


class DiseaseModel:
    """A trained pipeline plus everything needed to validate and explain inputs."""

    def __init__(self, bundle: dict[str, Any]):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.features: list[dict] = bundle["features"]
        self.feature_names: list[str] = [f["name"] for f in self.features]
        self._by_name = {f["name"]: f for f in self.features}
        self.reference: dict[str, float] = bundle["reference"]

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: Path) -> DiseaseModel:
        bundle = joblib.load(path)
        trained_with = bundle.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            log.warning(
                "%s was trained with scikit-learn %s but %s is installed; retrain if "
                "predictions look wrong", path, trained_with, sklearn.__version__,
            )  # fmt: skip
        return cls(bundle)

    # --------------------------------------------------------------- properties
    @property
    def id(self) -> str:
        return self.bundle["disease"]

    @property
    def name(self) -> str:
        return self.bundle["name"]

    @property
    def threshold(self) -> float:
        return float(self.bundle["threshold"])

    def summary(self) -> dict:
        b = self.bundle
        return {
            "id": b["disease"],
            "name": b["name"],
            "description": b["description"],
            "positive_label": b["positive_label"],
            "negative_label": b["negative_label"],
            "model": b["model_display_name"],
            "threshold": round(self.threshold, 4),
            "n_features": len(self.features),
            "metrics": b["metrics"],
            "trained_at": b["trained_at"],
            "source": b["source"],
        }

    def schema(self) -> dict:
        return {
            **self.summary(),
            "features": self.features,
            "examples": self.bundle.get("examples", {}),
            "risk_bands": [{"below": u, "level": n} for u, n in RISK_BANDS],
            "disclaimer": DISCLAIMER,
        }

    # --------------------------------------------------------------- validation
    def validate(self, record: Mapping[str, Any]) -> dict[str, float | None]:
        """Check one raw input record; return it normalised or raise ValidationError."""
        errors: list[str] = []
        unknown = sorted(set(record) - set(self.feature_names))
        if unknown:
            errors.append(f"unknown fields: {', '.join(unknown)}")
        clean: dict[str, float | None] = {}
        for f in self.features:
            name, value = f["name"], record.get(f["name"])
            if value is None or (isinstance(value, float) and np.isnan(value)):
                if f["required"]:
                    errors.append(f"'{name}' is required")
                clean[name] = None
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"'{name}' must be a number, got {value!r}")
                continue
            if f["options"]:
                allowed = {o["value"] for o in f["options"]}
                if number not in allowed:
                    errors.append(f"'{name}' must be one of {sorted(allowed)}, got {value!r}")
            elif not (f["min"] <= number <= f["max"]):
                errors.append(f"'{name}' must be between {f['min']} and {f['max']}, got {value!r}")
            clean[name] = number
        if errors:
            raise ValidationError(errors)
        return clean

    # --------------------------------------------------------------- prediction
    def _frame(self, records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
        rows = [[r.get(name) for name in self.feature_names] for r in records]
        return pd.DataFrame(rows, columns=self.feature_names, dtype=float)

    def predict_proba(self, records: Iterable[Mapping[str, Any]]) -> np.ndarray:
        return self.pipeline.predict_proba(self._frame(records))[:, 1]

    def _display(self, name: str, value: float | None) -> str:
        f = self._by_name[name]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "not measured"
        if f["options"]:
            labels = {o["value"]: o["label"] for o in f["options"]}
            return labels.get(int(value), str(value))
        shown = f"{value:g}"
        return f"{shown} {f['unit']}".strip() if f["unit"] not in ("", "count") else shown

    def predict(
        self, records: list[Mapping[str, Any]], explain: bool = True, top_k: int = 5
    ) -> list[dict]:
        """Validate, score and (optionally) explain a batch of records."""
        if len(records) > MAX_BATCH:
            raise ValidationError([f"at most {MAX_BATCH} records per request"])
        clean = []
        for i, record in enumerate(records):
            try:
                clean.append(self.validate(record))
            except ValidationError as exc:
                prefix = f"record {i}: " if len(records) > 1 else ""
                raise ValidationError([prefix + e for e in exc.errors]) from None

        X = self._frame(clean)
        n, k = len(X), len(self.feature_names)
        if explain:
            # Occlusion explanation: for each feature, swap the patient's value for
            # the training population's typical value and see how much the predicted
            # probability moves. One vectorised predict call for the whole batch.
            ref = np.array([self.reference[name] for name in self.feature_names])
            perturbed = np.repeat(X.to_numpy(), k, axis=0)
            cols = np.tile(np.arange(k), n)
            perturbed[np.arange(n * k), cols] = ref[cols]
            stacked = np.vstack([X.to_numpy(), perturbed])
            probs = self.pipeline.predict_proba(pd.DataFrame(stacked, columns=self.feature_names))[
                :, 1
            ]
            proba, occluded = probs[:n], probs[n:].reshape(n, k)
        else:
            proba = self.pipeline.predict_proba(X)[:, 1]

        results = []
        for i in range(n):
            p = float(proba[i])
            positive = p >= self.threshold
            result = {
                "disease": self.id,
                "probability": round(p, 4),
                "prediction": int(positive),
                "label": self.bundle["positive_label" if positive else "negative_label"],
                "risk_level": risk_level(p),
                "threshold": round(self.threshold, 4),
            }
            if explain:
                impacts = p - occluded[i]
                order = np.argsort(-np.abs(impacts))
                result["factors"] = [
                    {
                        "feature": self.feature_names[j],
                        "label": self._by_name[self.feature_names[j]]["label"],
                        "value": clean[i][self.feature_names[j]],
                        "display_value": self._display(
                            self.feature_names[j], clean[i][self.feature_names[j]]
                        ),
                        "typical_value": self._display(
                            self.feature_names[j], self.reference[self.feature_names[j]]
                        ),
                        "impact": round(float(impacts[j]), 4),
                        "direction": "increases" if impacts[j] > 0 else "decreases",
                    }
                    for j in order[:top_k]
                    if abs(impacts[j]) >= 0.001
                ]
            results.append(result)
        return results

    def predict_one(self, record: Mapping[str, Any], explain: bool = True, top_k: int = 5) -> dict:
        return self.predict([record], explain=explain, top_k=top_k)[0]


def _display_rank(disease_id: str) -> tuple[int, str]:
    """Registry order first (as declared in ``diseases/__init__``), then alphabetical."""
    from disease_prediction.registry import list_specs

    order = [s.id for s in list_specs()]
    return (order.index(disease_id) if disease_id in order else len(order), disease_id)


class ModelStore:
    """Discovers and holds every trained bundle under ``models_dir``."""

    def __init__(self, models_dir: Path | None = None):
        self.models_dir = Path(models_dir or config.models_dir())
        self._models: dict[str, DiseaseModel] = {}
        self.errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self._models.clear()
        self.errors.clear()
        for path in sorted(self.models_dir.glob("*/model.joblib")):
            try:
                model = DiseaseModel.load(path)
                self._models[model.id] = model
                log.info("Loaded %s (%s)", model.id, model.bundle["model_display_name"])
            except Exception as exc:  # keep serving the other diseases
                self.errors[path.parent.name] = str(exc)
                log.exception("Failed to load %s", path)
        self._models = dict(sorted(self._models.items(), key=lambda kv: _display_rank(kv[0])))
        if not self._models:
            log.warning(
                "No trained models in %s — run `disease-prediction train --all`", self.models_dir
            )

    def get(self, disease_id: str) -> DiseaseModel:
        try:
            return self._models[disease_id]
        except KeyError:
            raise KeyError(f"No trained model for '{disease_id}'") from None

    def __iter__(self) -> Iterator[DiseaseModel]:
        return iter(self._models.values())

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, disease_id: str) -> bool:
        return disease_id in self._models

    @property
    def ids(self) -> list[str]:
        return list(self._models)
