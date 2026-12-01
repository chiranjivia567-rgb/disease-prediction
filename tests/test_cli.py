import json

import pandas as pd

from disease_prediction.cli import main


def test_list(capsys, artifacts, monkeypatch):
    monkeypatch.setenv("DP_MODELS_DIR", str(artifacts["models"]))
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "heart_disease" in out and "trained" in out


def test_predict_csv_round_trip(tmp_path, artifacts, monkeypatch, store):
    monkeypatch.setenv("DP_MODELS_DIR", str(artifacts["models"]))
    examples = store.get("diabetes").bundle["examples"]
    src = tmp_path / "patients.csv"
    pd.DataFrame([examples["positive"], examples["negative"]]).to_csv(src, index=False)
    out = tmp_path / "scored.csv"
    assert (
        main(["predict", "--disease", "diabetes", "--input", str(src), "--output", str(out)]) == 0
    )
    scored = pd.read_csv(out)
    assert list(scored["prediction"]) == [1, 0]
    assert {"probability", "risk_level", "top_factors"} <= set(scored.columns)


def test_predict_json(capsys, tmp_path, artifacts, monkeypatch, store):
    monkeypatch.setenv("DP_MODELS_DIR", str(artifacts["models"]))
    src = tmp_path / "patient.json"
    src.write_text(json.dumps(store.get("heart_disease").bundle["examples"]["negative"]))
    assert main(["predict", "--disease", "heart_disease", "--input", str(src)]) == 0
    assert json.loads(capsys.readouterr().out)["prediction"] == 0


def test_predict_invalid_input(capsys, tmp_path, artifacts, monkeypatch):
    monkeypatch.setenv("DP_MODELS_DIR", str(artifacts["models"]))
    src = tmp_path / "bad.json"
    src.write_text(json.dumps({"glucose": 5}))
    assert main(["predict", "--disease", "diabetes", "--input", str(src)]) == 1
    assert "Invalid input" in capsys.readouterr().err


def test_unknown_disease(capsys):
    assert main(["download", "--disease", "flu"]) == 2
    assert "Unknown disease" in capsys.readouterr().err
