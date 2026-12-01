"""Type 2 diabetes — Pima Indians Diabetes dataset (768 patients)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from disease_prediction.data import fetch
from disease_prediction.registry import TARGET, DiseaseSpec, FeatureSpec, register

# Originally hosted by UCI (since withdrawn there); OpenML keeps the canonical copy.
URL = "https://openml.org/data/v1/download/37/diabetes.arff"
SHA256 = "4eddd5b2b64679e8888348e306520a393d6a28e1ddc9643cfb76fc5d912d6d40"
FILENAME = "diabetes.csv"

_RENAME = {
    "preg": "pregnancies",
    "plas": "glucose",
    "pres": "blood_pressure",
    "skin": "skin_thickness",
    "insu": "insulin",
    "mass": "bmi",
    "pedi": "diabetes_pedigree",
}

# In the raw data a value of 0 in these columns means "not measured" — a living
# person cannot have a BMI or glucose of 0.
ZERO_MEANS_MISSING = ("glucose", "blood_pressure", "skin_thickness", "insulin", "bmi")


def _parse_arff(text: str) -> pd.DataFrame:
    header, _, body = text.partition("@data")
    columns = [
        line.split()[1].strip("'\"")
        for line in header.splitlines()
        if line.lower().startswith("@attribute")
    ]
    return pd.read_csv(StringIO(body.strip()), header=None, names=columns, skipinitialspace=True)


def download(data_dir: Path) -> Path:
    raw = _parse_arff(fetch(URL, SHA256).decode("utf-8"))
    df = raw.rename(columns=_RENAME)
    df[TARGET] = (df.pop("class").str.strip() == "tested_positive").astype(int)
    path = data_dir / FILENAME
    df.to_csv(path, index=False)
    return path


def load(data_dir: Path) -> pd.DataFrame:
    """Load the raw CSV and turn impossible zeros into missing values.

    The raw file is kept untouched on disk; cleaning happens here so it is
    reproducible. Inside the model pipeline the imputer fills these gaps with the
    training median and adds a "was missing" indicator column, so the model can
    still learn from the fact that a test was not performed. The API applies the
    same rule from the other side: these fields reject 0 and accept "empty".
    """
    path = data_dir / FILENAME
    if not path.exists():
        download(data_dir)
    df = pd.read_csv(path)
    df[list(ZERO_MEANS_MISSING)] = df[list(ZERO_MEANS_MISSING)].replace(0, np.nan)
    return df


SPEC = register(
    DiseaseSpec(
        id="diabetes",
        name="Diabetes",
        description=(
            "Estimates the probability of type 2 diabetes (WHO criteria) from pregnancy "
            "history, an oral glucose tolerance test, body measurements and family history."
        ),
        positive_label="Diabetes likely",
        negative_label="Diabetes unlikely",
        source="https://www.openml.org/d/37",
        citation=(
            "Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). "
            "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. "
            "Proc. Symposium on Computer Applications in Medical Care, 261-265."
        ),
        loader=load,
        downloader=download,
        notes=(
            "All 768 patients are Pima Indian women aged 21 or older; the model should not "
            "be assumed to transfer to men, children or other populations.",
            "Zeros in glucose, blood pressure, skin thickness, insulin and BMI are treated as "
            "missing measurements (insulin is missing for ~49% of patients).",
        ),
        features=(
            FeatureSpec(
                "pregnancies",
                "Pregnancies",
                unit="count",
                group="History",
                description="Number of times pregnant.",
                min=0,
                max=20,
                step=1,
            ),
            FeatureSpec(
                "age",
                "Age",
                unit="years",
                group="History",
                min=21,
                max=100,
                step=1,
                description="The training data covers women aged 21-81.",
            ),
            FeatureSpec(
                "diabetes_pedigree",
                "Diabetes pedigree function",
                group="History",
                description="Score summarising diabetes in the family history "
                "(higher = stronger genetic predisposition).",
                min=0.05,
                max=3.0,
                step=0.001,
            ),
            FeatureSpec(
                "glucose",
                "Plasma glucose",
                unit="mg/dL",
                group="Lab results",
                description="Glucose 2 hours into an oral glucose tolerance test.",
                min=40,
                max=300,
                step=1,
            ),
            FeatureSpec(
                "insulin",
                "Serum insulin",
                unit="µU/mL",
                group="Lab results",
                description="2-hour serum insulin. Leave empty if not measured.",
                min=10,
                max=900,
                step=1,
                required=False,
            ),
            FeatureSpec(
                "bmi",
                "Body mass index",
                unit="kg/m²",
                group="Body measurements",
                min=10,
                max=80,
                step=0.1,
            ),
            FeatureSpec(
                "skin_thickness",
                "Triceps skinfold",
                unit="mm",
                group="Body measurements",
                description="Triceps skinfold thickness. Leave empty if not measured.",
                min=5,
                max=100,
                step=1,
                required=False,
            ),
            FeatureSpec(
                "blood_pressure",
                "Diastolic blood pressure",
                unit="mm Hg",
                group="Body measurements",
                min=20,
                max=150,
                step=1,
                required=False,
            ),
        ),
    )
)
