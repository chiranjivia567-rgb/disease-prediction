import json

import numpy as np
import pytest

from disease_prediction.evaluation import bootstrap_ci, choose_threshold, compute_metrics

MIN_ROC_AUC = {"heart_disease": 0.85, "diabetes": 0.75, "breast_cancer": 0.97}


def test_training_writes_all_artifacts(artifacts):
    for disease_id in MIN_ROC_AUC:
        assert (artifacts["models"] / disease_id / "model.joblib").exists()
        meta = json.loads((artifacts["models"] / disease_id / "metadata.json").read_text())
        assert "pipeline" not in meta
        report = artifacts["reports"] / disease_id
        for name in ("metrics.json", "leaderboard.csv", "model_card.md"):
            assert (report / name).exists(), name
        figures = {p.name for p in (report / "figures").glob("*.png")}
        assert figures == {
            "model_comparison.png", "roc_curves.png", "precision_recall.png",
            "confusion_matrix.png", "calibration.png", "feature_importance.png",
        }  # fmt: skip
    assert (artifacts["reports"] / "summary.md").exists()


@pytest.mark.parametrize("disease_id", MIN_ROC_AUC)
def test_models_beat_minimum_quality(artifacts, disease_id):
    m = json.loads((artifacts["reports"] / disease_id / "metrics.json").read_text())
    test = m["test"]["at_tuned_threshold"]
    assert test["roc_auc"] >= MIN_ROC_AUC[disease_id]
    lo, hi = m["test"]["roc_auc_95ci"]
    assert lo <= test["roc_auc"] <= hi
    assert 0 < m["threshold"] < 1
    # selection must use cross-validation, not the test set
    best = max(m["leaderboard"], key=lambda r: r["cv_roc_auc_mean"])
    assert best["model"] == m["model"]


def test_compute_metrics_confusion_matrix():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["recall"] == 0.5 and m["specificity"] == 0.5
    assert compute_metrics(y, p, threshold=0.35)["recall"] == 1.0


def test_choose_threshold_separates_perfectly():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    for strategy in ("youden", "fbeta"):
        t = choose_threshold(y, p, strategy=strategy)
        assert 0.3 < t <= 0.7
        assert ((p >= t) == y.astype(bool)).all()
    with pytest.raises(ValueError):
        choose_threshold(y, p, strategy="magic")


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.25, 300), 0, 1)
    lo, hi = bootstrap_ci(y, p, n_boot=200)
    from sklearn.metrics import roc_auc_score

    assert lo < roc_auc_score(y, p) < hi
