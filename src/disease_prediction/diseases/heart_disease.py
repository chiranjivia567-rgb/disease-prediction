"""Heart disease — UCI Cleveland Clinic Foundation dataset (303 patients)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd

from disease_prediction.data import fetch
from disease_prediction.registry import TARGET, DiseaseSpec, FeatureSpec, register

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
FILENAME = "heart_disease.csv"

_RAW_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]  # fmt: skip
_RENAME = {
    "cp": "chest_pain_type",
    "trestbps": "resting_bp",
    "chol": "cholesterol",
    "fbs": "fasting_blood_sugar",
    "restecg": "rest_ecg",
    "thalach": "max_heart_rate",
    "exang": "exercise_angina",
    "oldpeak": "st_depression",
    "slope": "st_slope",
    "ca": "num_major_vessels",
    "thal": "thalassemia",
}


def download(data_dir: Path) -> Path:
    raw = pd.read_csv(BytesIO(fetch(URL, SHA256)), header=None, names=_RAW_COLUMNS, na_values="?")
    df = raw.rename(columns=_RENAME)
    # The original label 'num' is 0 (no disease) to 4 (severe). The standard
    # benchmark task — and ours — is presence (1-4) vs absence (0).
    df[TARGET] = (df.pop("num") > 0).astype(int)
    path = data_dir / FILENAME
    df.to_csv(path, index=False)
    return path


def load(data_dir: Path) -> pd.DataFrame:
    path = data_dir / FILENAME
    if not path.exists():
        download(data_dir)
    return pd.read_csv(path)


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Add clinically motivated features (runs inside the model pipeline)."""
    X = X.copy()
    # Share of the age-predicted maximum heart rate (220 - age) reached during
    # the exercise test. Failing to reach ~85% ("chronotropic incompetence") is
    # an established marker of coronary artery disease.
    predicted_max = (220 - X["age"]).clip(lower=1)
    X["pct_max_heart_rate"] = X["max_heart_rate"] / predicted_max
    return X


SPEC = register(
    DiseaseSpec(
        id="heart_disease",
        name="Heart Disease",
        description=(
            "Estimates the probability of coronary artery disease (≥50% narrowing of a "
            "major vessel on angiography) from demographics, symptoms, routine labs and "
            "an exercise stress test."
        ),
        positive_label="Heart disease likely",
        negative_label="Heart disease unlikely",
        source="https://archive.ics.uci.edu/dataset/45/heart+disease",
        citation=(
            "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease "
            "[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X"
        ),
        loader=load,
        downloader=download,
        engineer=engineer,
        engineered_features=("pct_max_heart_rate",),
        notes=(
            "Cleveland subset only (303 patients, 1981-1984); the population is mostly "
            "middle-aged men referred for angiography, so risk in the general population "
            "is overstated.",
            "6 rows have missing values for major vessels / thalassemia; they are imputed "
            "inside the pipeline rather than dropped.",
        ),
        features=(
            FeatureSpec("age", "Age", unit="years", group="Demographics", min=18, max=100, step=1),
            FeatureSpec(
                "sex", "Sex", kind="binary", group="Demographics", options={0: "Female", 1: "Male"}
            ),
            FeatureSpec(
                "chest_pain_type",
                "Chest pain type",
                kind="categorical",
                group="Symptoms",
                description="Type of chest pain the patient experiences.",
                options={
                    1: "Typical angina",
                    2: "Atypical angina",
                    3: "Non-anginal pain",
                    4: "Asymptomatic",
                },
            ),
            FeatureSpec(
                "exercise_angina",
                "Exercise-induced angina",
                kind="binary",
                group="Symptoms",
                description="Chest pain triggered by exercise.",
                options={0: "No", 1: "Yes"},
            ),
            FeatureSpec(
                "resting_bp",
                "Resting blood pressure",
                unit="mm Hg",
                group="Vitals & labs",
                description="Systolic blood pressure on admission.",
                min=60,
                max=250,
                step=1,
            ),
            FeatureSpec(
                "cholesterol",
                "Serum cholesterol",
                unit="mg/dL",
                group="Vitals & labs",
                min=80,
                max=700,
                step=1,
            ),
            FeatureSpec(
                "fasting_blood_sugar",
                "Fasting blood sugar",
                kind="binary",
                group="Vitals & labs",
                options={0: "≤ 120 mg/dL", 1: "> 120 mg/dL"},
            ),
            FeatureSpec(
                "rest_ecg",
                "Resting ECG",
                kind="categorical",
                group="ECG & stress test",
                options={
                    0: "Normal",
                    1: "ST-T wave abnormality",
                    2: "Left ventricular hypertrophy",
                },
            ),
            FeatureSpec(
                "max_heart_rate",
                "Max heart rate achieved",
                unit="bpm",
                group="ECG & stress test",
                description="Peak heart rate during the exercise test.",
                min=50,
                max=250,
                step=1,
            ),
            FeatureSpec(
                "st_depression",
                "ST depression",
                unit="mm",
                group="ECG & stress test",
                description="ST-segment depression induced by exercise relative to rest.",
                min=0,
                max=10,
                step=0.1,
            ),
            FeatureSpec(
                "st_slope",
                "ST slope",
                kind="categorical",
                group="ECG & stress test",
                description="Slope of the peak-exercise ST segment.",
                options={1: "Upsloping", 2: "Flat", 3: "Downsloping"},
            ),
            FeatureSpec(
                "num_major_vessels",
                "Major vessels coloured",
                group="Imaging",
                description="Number of major vessels (0-3) coloured by fluoroscopy.",
                min=0,
                max=3,
                step=1,
                required=False,
            ),
            FeatureSpec(
                "thalassemia",
                "Thallium stress test",
                kind="categorical",
                group="Imaging",
                description="Result of the thallium myocardial perfusion scan.",
                options={3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
                required=False,
            ),
        ),
    )
)
