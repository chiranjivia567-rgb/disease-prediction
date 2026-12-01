import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == ["heart_disease", "diabetes", "breast_cancer"]
    assert "X-Process-Time-Ms" in r.headers


def test_list_diseases(client):
    r = client.get("/api/v1/diseases")
    assert r.status_code == 200
    items = r.json()
    assert [d["id"] for d in items] == ["heart_disease", "diabetes", "breast_cancer"]
    assert all(0.5 < d["metrics"]["roc_auc"] <= 1 for d in items)


def test_schema(client):
    r = client.get("/api/v1/diseases/heart_disease")
    assert r.status_code == 200
    schema = r.json()
    assert len(schema["features"]) == 13
    assert {"positive", "negative"} <= set(schema["examples"])
    cp = next(f for f in schema["features"] if f["name"] == "chest_pain_type")
    assert [o["value"] for o in cp["options"]] == [1, 2, 3, 4]
    assert "disclaimer" in schema


def test_schema_unknown_disease(client):
    r = client.get("/api/v1/diseases/flu")
    assert r.status_code == 404
    assert "flu" in r.json()["detail"]


@pytest.mark.parametrize("disease_id", ["heart_disease", "diabetes", "breast_cancer"])
def test_predict_examples(client, disease_id):
    examples = client.get(f"/api/v1/diseases/{disease_id}").json()["examples"]
    r = client.post(f"/api/v1/diseases/{disease_id}/predict", json=examples["positive"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] == 1
    assert 0 <= body["probability"] <= 1
    assert body["factors"]
    assert body["disclaimer"]


def test_predict_query_params(client):
    example = client.get("/api/v1/diseases/diabetes").json()["examples"]["negative"]
    r = client.post("/api/v1/diseases/diabetes/predict?explain=false", json=example)
    assert r.json()["factors"] is None
    r = client.post("/api/v1/diseases/diabetes/predict?top_k=2", json=example)
    assert len(r.json()["factors"]) <= 2


def test_predict_rejects_out_of_range(client):
    example = client.get("/api/v1/diseases/heart_disease").json()["examples"]["positive"]
    r = client.post("/api/v1/diseases/heart_disease/predict", json={**example, "cholesterol": 5000})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail[0]["loc"][-1] == "cholesterol"


def test_predict_rejects_bad_category_and_extra_fields(client):
    example = client.get("/api/v1/diseases/heart_disease").json()["examples"]["positive"]
    r = client.post(
        "/api/v1/diseases/heart_disease/predict",
        json={**example, "chest_pain_type": 9, "shoe_size": 42},
    )
    assert r.status_code == 422
    fields = {e["loc"][-1] for e in r.json()["detail"]}
    assert {"chest_pain_type", "shoe_size"} <= fields


def test_predict_requires_required_fields(client):
    r = client.post("/api/v1/diseases/diabetes/predict", json={"glucose": 120})
    assert r.status_code == 422
    missing = {e["loc"][-1] for e in r.json()["detail"] if e["type"] == "missing"}
    assert {"age", "bmi", "pregnancies", "diabetes_pedigree"} <= missing
    assert "insulin" not in missing  # optional


def test_batch(client):
    examples = client.get("/api/v1/diseases/breast_cancer").json()["examples"]
    payload = {"records": [examples["positive"], examples["negative"]]}
    r = client.post("/api/v1/diseases/breast_cancer/predict/batch", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert [p["prediction"] for p in body["predictions"]] == [1, 0]


def test_batch_rejects_empty(client):
    r = client.post("/api/v1/diseases/breast_cancer/predict/batch", json={"records": []})
    assert r.status_code == 422


def test_openapi_documents_every_disease(client):
    spec = client.get("/openapi.json").json()
    for disease_id in ("heart_disease", "diabetes", "breast_cancer"):
        assert f"/api/v1/diseases/{disease_id}/predict" in spec["paths"]
    assert "HeartDiseaseInput" in spec["components"]["schemas"]


def test_web_app_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Disease Risk Predictor" in r.text
    assert r.headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").status_code == 200


def test_empty_models_dir_reports_degraded(tmp_path):
    from fastapi.testclient import TestClient

    from disease_prediction.api.app import create_app

    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.get("/api/v1/diseases").json() == []
