"""Declarative description of every supported disease.

A :class:`DiseaseSpec` is the single source of truth for a dataset: which columns
are features, what they mean clinically, which values are valid and how to load
the data. Training, the API's request validation and the web form are all built
from it, so they can never drift apart.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

FeatureKind = Literal["numeric", "binary", "categorical"]
TARGET = "target"


@dataclass(frozen=True)
class FeatureSpec:
    """One input variable of a model."""

    name: str
    label: str
    kind: FeatureKind = "numeric"
    description: str = ""
    unit: str = ""
    group: str = "Measurements"
    min: float | None = None  # None -> derived from training data
    max: float | None = None
    step: float | None = None  # UI hint for number inputs
    options: dict[int, str] | None = None  # value -> label, for binary/categorical
    required: bool = True

    def __post_init__(self) -> None:
        if self.kind in ("binary", "categorical") and not self.options:
            raise ValueError(f"Feature '{self.name}' is {self.kind} but has no options")
        if self.kind == "binary" and set(self.options or {}) != {0, 1}:
            raise ValueError(f"Binary feature '{self.name}' must have options {{0, 1}}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DiseaseSpec:
    """Everything the pipeline needs to know about one disease dataset."""

    id: str
    name: str
    description: str
    positive_label: str
    negative_label: str
    features: tuple[FeatureSpec, ...]
    loader: Callable[[Path], pd.DataFrame]
    source: str
    citation: str
    downloader: Callable[[Path], Path] | None = None
    # Module-level (picklable) function applied inside the model pipeline before
    # preprocessing. It receives the raw feature frame and returns a new frame.
    engineer: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    engineered_features: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    def features_of_kind(self, kind: FeatureKind) -> list[str]:
        return [f.name for f in self.features if f.kind == kind]

    def feature(self, name: str) -> FeatureSpec:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)


_REGISTRY: dict[str, DiseaseSpec] = {}
_LOADED = False


def register(spec: DiseaseSpec) -> DiseaseSpec:
    if spec.id in _REGISTRY:
        raise ValueError(f"Disease '{spec.id}' is already registered")
    names = spec.feature_names
    if len(names) != len(set(names)):
        raise ValueError(f"Disease '{spec.id}' has duplicate feature names")
    if TARGET in names:
        raise ValueError(f"'{TARGET}' is reserved for the label column")
    _REGISTRY[spec.id] = spec
    return spec


def _ensure_loaded() -> None:
    global _LOADED
    if not _LOADED:
        importlib.import_module("disease_prediction.diseases")
        _LOADED = True


def get_spec(disease_id: str) -> DiseaseSpec:
    _ensure_loaded()
    try:
        return _REGISTRY[disease_id]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown disease '{disease_id}'. Known: {known}") from None


def list_specs() -> list[DiseaseSpec]:
    _ensure_loaded()
    return list(_REGISTRY.values())
