"""Breast cancer — Wisconsin Diagnostic Breast Cancer dataset (569 tumours).

The data ships with scikit-learn, so no download is needed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from disease_prediction.registry import TARGET, DiseaseSpec, FeatureSpec, register

_MEASURES = {
    "radius": ("Radius", "Mean distance from the centre to points on the cell nucleus perimeter."),
    "texture": ("Texture", "Standard deviation of grey-scale values in the nucleus."),
    "perimeter": ("Perimeter", "Perimeter of the nucleus."),
    "area": ("Area", "Area of the nucleus."),
    "smoothness": ("Smoothness", "Local variation in radius lengths."),
    "compactness": ("Compactness", "Perimeter² / area − 1."),
    "concavity": ("Concavity", "Severity of concave portions of the contour."),
    "concave points": ("Concave points", "Number of concave portions of the contour."),
    "symmetry": ("Symmetry", "Symmetry of the nucleus."),
    "fractal dimension": ("Fractal dimension", "'Coastline approximation' − 1."),
}
# sklearn stat key -> (name prefix, UI group, short label, description)
_STATS = {
    "mean": ("mean", "Mean values", "mean", "Average over all nuclei in the image."),
    "error": ("se", "Standard error", "SE", "Standard error over all nuclei in the image."),
    "worst": ("worst", "Worst values", "worst", "Mean of the three largest values in the image."),
}


def _snake(name: str) -> str:
    return name.replace(" ", "_")


def _column_name(stat: str, measure: str) -> str:
    # scikit-learn names: "mean radius", "radius error", "worst radius"
    return f"{measure} error" if stat == "error" else f"{stat} {measure}"


def _feature_name(stat: str, measure: str) -> str:
    return _snake(f"{_STATS[stat][0]} {measure}")


def load(_data_dir: Path) -> pd.DataFrame:
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.rename(
        columns={_column_name(s, m): _feature_name(s, m) for s in _STATS for m in _MEASURES}
    )
    # scikit-learn encodes malignant=0, benign=1. We predict the disease, so flip it.
    df[TARGET] = 1 - df.pop("target")
    return df


def _features() -> tuple[FeatureSpec, ...]:
    features = []
    for stat, (_, group, short, stat_desc) in _STATS.items():
        for measure, (label, desc) in _MEASURES.items():
            features.append(
                FeatureSpec(
                    _feature_name(stat, measure),
                    f"{label} ({short})",
                    group=group,
                    description=f"{desc} {stat_desc}",
                )
            )
    return tuple(features)


SPEC = register(
    DiseaseSpec(
        id="breast_cancer",
        name="Breast Cancer",
        description=(
            "Classifies a breast mass as malignant or benign from 30 measurements of cell "
            "nuclei in a digitised fine-needle aspirate (FNA) image."
        ),
        positive_label="Malignant (cancer likely)",
        negative_label="Benign (cancer unlikely)",
        source="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        citation=(
            "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer "
            "Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C5DW2B"
        ),
        loader=load,
        notes=(
            "Inputs are image-analysis measurements, not something a patient can self-report; "
            "the model is a decision aid for interpreting FNA cytology.",
            "Many of the 30 features are strongly correlated (radius, perimeter and area), so "
            "per-feature importances should be read as a group.",
        ),
        features=_features(),
    )
)
