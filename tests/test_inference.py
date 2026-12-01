import pytest

from disease_prediction.inference import MAX_BATCH, ValidationError, risk_level


def test_store_loads_all_models_in_order(store):
    assert store.ids == ["heart_disease", "diabetes", "breast_cancer"]
    assert len(store) == 3 and "diabetes" in store
    with pytest.raises(KeyError):
        store.get("flu")


@pytest.mark.parametrize("disease_id", ["heart_disease", "diabetes", "breast_cancer"])
def test_examples_round_trip(store, disease_id):
    model = store.get(disease_id)
    examples = model.bundle["examples"]
    pos = model.predict_one(examples["positive"])
    neg = model.predict_one(examples["negative"])
    assert pos["prediction"] == 1 and neg["prediction"] == 0
    assert pos["probability"] > neg["probability"]
    assert pos["label"] == model.bundle["positive_label"]


def test_prediction_shape_and_explanations(store):
    model = store.get("heart_disease")
    result = model.predict_one(model.bundle["examples"]["positive"], top_k=4)
    assert set(result) >= {
        "probability",
        "prediction",
        "label",
        "risk_level",
        "threshold",
        "factors",
    }
    factors = result["factors"]
    assert 0 < len(factors) <= 4
    impacts = [abs(f["impact"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    for f in factors:
        assert f["direction"] == ("increases" if f["impact"] > 0 else "decreases")
        assert f["display_value"] and f["typical_value"]


def test_categorical_values_are_shown_by_label(store):
    model = store.get("heart_disease")
    record = dict(model.bundle["examples"]["positive"], thalassemia=7)
    factors = model.predict_one(record, top_k=13)["factors"]
    thal = next((f for f in factors if f["feature"] == "thalassemia"), None)
    if thal:
        assert thal["display_value"] == "Reversible defect"


def test_optional_fields_can_be_missing(store):
    model = store.get("diabetes")
    record = dict(model.bundle["examples"]["positive"])
    record["insulin"] = None
    record.pop("skin_thickness", None)
    result = model.predict_one(record)
    assert 0 <= result["probability"] <= 1


def test_explain_false_skips_factors(store):
    model = store.get("breast_cancer")
    assert "factors" not in model.predict_one(model.bundle["examples"]["negative"], explain=False)


def test_validation_errors_are_collected(store):
    model = store.get("diabetes")
    with pytest.raises(ValidationError) as exc:
        model.predict_one({"glucose": 1000, "bmi": "heavy", "nonsense": 1})
    errors = " | ".join(exc.value.errors)
    assert "unknown fields: nonsense" in errors
    assert "'glucose' must be between" in errors
    assert "'bmi' must be a number" in errors
    assert "'age' is required" in errors


def test_categorical_validation(store):
    model = store.get("heart_disease")
    record = dict(model.bundle["examples"]["positive"], chest_pain_type=9)
    with pytest.raises(ValidationError, match="must be one of"):
        model.predict_one(record)


def test_batch_limit(store):
    model = store.get("diabetes")
    with pytest.raises(ValidationError, match="at most"):
        model.predict([{}] * (MAX_BATCH + 1))


def test_batch_matches_single(store):
    model = store.get("breast_cancer")
    records = [model.bundle["examples"]["positive"], model.bundle["examples"]["negative"]]
    batch = model.predict(records)
    singles = [model.predict_one(r) for r in records]
    assert [b["probability"] for b in batch] == [s["probability"] for s in singles]


@pytest.mark.parametrize(
    ("p", "level"), [(0.0, "low"), (0.29, "low"), (0.3, "moderate"), (0.59, "moderate"),
                     (0.6, "high"), (1.0, "high")],
)  # fmt: skip
def test_risk_levels(p, level):
    assert risk_level(p) == level


def test_empty_optional_field_equals_typical_value(store):
    # Missingness in the training data is a collection artefact; an empty optional
    # field must behave exactly like the training median, not shift the risk.
    model = store.get("diabetes")
    record = dict(model.bundle["examples"]["positive"])
    empty = model.predict_one({**record, "blood_pressure": None}, explain=False)
    typical = model.predict_one(
        {**record, "blood_pressure": model.reference["blood_pressure"]}, explain=False
    )
    assert empty["probability"] == typical["probability"]
