import pandas as pd
import pytest

from disease_prediction.data import load_dataset, validate_frame
from disease_prediction.diseases.diabetes import ZERO_MEANS_MISSING
from disease_prediction.registry import TARGET, FeatureSpec, get_spec, list_specs

EXPECTED = {  # rows, features, positives — the published dataset sizes
    "heart_disease": (303, 13, 139),
    "diabetes": (768, 8, 268),
    "breast_cancer": (569, 30, 212),
}


def test_registry_lists_all_diseases_in_display_order():
    assert [s.id for s in list_specs()] == ["heart_disease", "diabetes", "breast_cancer"]


def test_unknown_disease_has_helpful_error():
    with pytest.raises(KeyError, match="Known: breast_cancer, diabetes, heart_disease"):
        get_spec("flu")


@pytest.mark.parametrize("disease_id", EXPECTED)
def test_dataset_shape_and_target(disease_id):
    spec = get_spec(disease_id)
    df = load_dataset(spec)
    rows, n_features, positives = EXPECTED[disease_id]
    assert df.shape == (rows, n_features + 1)
    assert list(df.columns[:-1]) == spec.feature_names
    assert set(df[TARGET].unique()) == {0, 1}
    assert int(df[TARGET].sum()) == positives


def test_diabetes_impossible_zeros_become_missing():
    df = load_dataset(get_spec("diabetes"))
    for col in ZERO_MEANS_MISSING:
        assert (df[col] == 0).sum() == 0
    assert df["insulin"].isna().sum() == 374  # documented: ~49% unmeasured
    assert (df["pregnancies"] == 0).sum() > 0  # a real zero is kept


def test_heart_engineered_feature():
    spec = get_spec("heart_disease")
    X = pd.DataFrame({"age": [60.0], "max_heart_rate": [128.0]})
    out = spec.engineer(X)
    assert out["pct_max_heart_rate"].iloc[0] == pytest.approx(128 / 160)
    assert "pct_max_heart_rate" not in X  # input frame is not mutated


def test_validate_frame_rejects_undocumented_category():
    spec = get_spec("heart_disease")
    df = load_dataset(spec)
    df.loc[0, "chest_pain_type"] = 9
    with pytest.raises(ValueError, match="undocumented values"):
        validate_frame(spec, df)


def test_validate_frame_rejects_out_of_range():
    spec = get_spec("heart_disease")
    df = load_dataset(spec)
    df.loc[0, "cholesterol"] = 5000
    with pytest.raises(ValueError, match="outside the declared range"):
        validate_frame(spec, df)


def test_feature_spec_checks_options():
    with pytest.raises(ValueError, match="has no options"):
        FeatureSpec("x", "X", kind="categorical")
    with pytest.raises(ValueError, match="must have options"):
        FeatureSpec("x", "X", kind="binary", options={1: "a", 2: "b"})
