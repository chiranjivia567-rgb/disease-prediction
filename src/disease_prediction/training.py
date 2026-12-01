"""End-to-end training: tune every candidate, select, calibrate the threshold,
evaluate on a held-out test set and write the deployable bundle plus reports.

Protocol (no test-set leakage at any step):

1. Stratified 80/20 split -> the 20% test set is touched exactly once, at the end.
2. For each model family, randomised hyper-parameter search with stratified
   5-fold cross-validation on the training set, optimising ROC-AUC.
3. The family with the best mean CV ROC-AUC is selected.
4. Its decision threshold is tuned on *out-of-fold* training predictions.
5. The selected, refitted pipeline is scored on the test set (with a bootstrap
   confidence interval) and explained with permutation importance.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from disease_prediction import __version__, config, evaluation, reporting
from disease_prediction.data import describe, load_dataset
from disease_prediction.features import build_pipeline
from disease_prediction.models import candidate_models
from disease_prediction.registry import TARGET, DiseaseSpec, get_spec, list_specs

log = logging.getLogger(__name__)

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "brier": "neg_brier_score",
}
BUNDLE_FORMAT = 1


@dataclass
class TrainConfig:
    n_iter: int = 40
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    models: tuple[str, ...] | None = None  # None = all candidates
    threshold_strategy: str = "youden"  # or "fbeta"
    threshold_beta: float = 2.0  # only used by "fbeta"
    n_jobs: int = -1
    make_plots: bool = True
    n_bootstrap: int = 1000
    importance_repeats: int = 20


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _round_sig(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


def resolve_features(spec: DiseaseSpec, X: pd.DataFrame) -> list[dict]:
    """Feature metadata for the API/UI: explicit ranges or ones derived from data."""
    resolved = []
    for f in spec.features:
        col = X[f.name].dropna()
        item = f.to_dict()
        if f.kind == "numeric":
            lo, hi = float(col.min()), float(col.max())
            span = (hi - lo) or abs(hi) or 1.0
            if item["min"] is None:
                item["min"] = 0.0 if lo >= 0 else _round_sig(lo - 0.5 * span)
            if item["max"] is None:
                item["max"] = _round_sig(hi + 0.5 * span)
            item["default"] = _round_sig(float(col.median()))
        else:
            item["default"] = int(col.mode().iloc[0])
        item["options"] = (
            [{"value": int(k), "label": v} for k, v in f.options.items()] if f.options else None
        )
        resolved.append(item)
    return resolved


def _reference_values(spec: DiseaseSpec, X: pd.DataFrame) -> dict[str, float]:
    """A 'typical patient': median for numeric inputs, most common value otherwise."""
    ref = {}
    for f in spec.features:
        col = X[f.name].dropna()
        ref[f.name] = float(col.median()) if f.kind == "numeric" else float(col.mode().iloc[0])
    return ref


def _record(row: pd.Series) -> dict:
    return {
        k: (None if pd.isna(v) else (int(v) if float(v).is_integer() else float(v)))
        for k, v in row.items()
    }


def _pick_examples(spec: DiseaseSpec, X_test, y_test, proba, threshold) -> dict[str, dict]:
    """A clear true positive and a clear true negative from the test set, for demos."""
    pred = proba >= threshold
    y = np.asarray(y_test)
    required = [f.name for f in spec.features if f.required]
    complete = X_test[required].notna().all(axis=1).to_numpy()  # must pass API validation
    examples = {}
    tp = np.where(pred & (y == 1) & complete)[0]
    tn = np.where(~pred & (y == 0) & complete)[0]
    if len(tp):
        # median-confidence true positive — representative, not the most extreme
        idx = tp[np.argsort(proba[tp])[len(tp) // 2]]
        examples["positive"] = _record(X_test.iloc[idx])
    if len(tn):
        idx = tn[np.argsort(proba[tn])[len(tn) // 2]]
        examples["negative"] = _record(X_test.iloc[idx])
    return examples


def train_disease(
    disease_id: str,
    cfg: TrainConfig | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    cfg = cfg or TrainConfig()
    spec = get_spec(disease_id)
    models_dir = (models_dir or config.models_dir()) / spec.id
    reports_dir = (reports_dir or config.reports_dir()) / spec.id
    figures_dir = reports_dir / "figures"
    started = time.perf_counter()

    df = load_dataset(spec, data_dir)
    summary = describe(df)
    log.info("%s: %s", spec.id, summary)
    X, y = df[spec.feature_names], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)

    candidates = candidate_models(cfg.random_state)
    if cfg.models:
        unknown = set(cfg.models) - set(candidates)
        if unknown:
            raise ValueError(f"Unknown models {sorted(unknown)}; choose from {sorted(candidates)}")
        candidates = {k: v for k, v in candidates.items() if k in cfg.models}

    leaderboard, fitted, test_probas = [], {}, {}
    for name, cand in candidates.items():
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            build_pipeline(spec, clone(cand.estimator)),
            {f"model__{k}": v for k, v in cand.params.items()},
            n_iter=cfg.n_iter,
            scoring=SCORING,
            refit="roc_auc",
            cv=cv,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        i = search.best_index_
        res = search.cv_results_
        row = {"model": name, "display_name": cand.display_name}
        for metric in SCORING:
            mean, std = res[f"mean_test_{metric}"][i], res[f"std_test_{metric}"][i]
            if metric == "brier":
                mean = -mean
            row[f"cv_{metric}_mean"] = float(mean)
            row[f"cv_{metric}_std"] = float(std)
        test_probas[name] = search.best_estimator_.predict_proba(X_test)[:, 1]
        row["test_roc_auc"] = float(evaluation.roc_auc_score(y_test, test_probas[name]))
        row["best_params"] = _jsonable(
            {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        )
        row["search_seconds"] = round(time.perf_counter() - t0, 1)
        leaderboard.append(row)
        fitted[name] = search.best_estimator_
        log.info(
            "%s | %-20s CV ROC-AUC %.4f ± %.4f | test %.4f | %.1fs",
            spec.id, cand.display_name, row["cv_roc_auc_mean"], row["cv_roc_auc_std"],
            row["test_roc_auc"], row["search_seconds"],
        )  # fmt: skip

    # Selection uses cross-validation only; the test column is reported, not used.
    best_row = max(leaderboard, key=lambda r: (r["cv_roc_auc_mean"], -r["cv_roc_auc_std"]))
    best_name = best_row["model"]
    best = fitted[best_name]
    log.info("%s: selected %s", spec.id, best_row["display_name"])

    oof = cross_val_predict(
        clone(best), X_train, y_train, cv=cv, method="predict_proba", n_jobs=cfg.n_jobs
    )[:, 1]
    threshold = evaluation.choose_threshold(
        y_train, oof, strategy=cfg.threshold_strategy, beta=cfg.threshold_beta
    )

    proba = test_probas[best_name]
    test_default = evaluation.compute_metrics(y_test, proba, 0.5)
    test_tuned = evaluation.compute_metrics(y_test, proba, threshold)
    ci = evaluation.bootstrap_ci(y_test, proba, n_boot=cfg.n_bootstrap, seed=cfg.random_state)

    perm = permutation_importance(
        best, X_test, y_test, scoring="roc_auc", n_repeats=cfg.importance_repeats,
        random_state=cfg.random_state, n_jobs=cfg.n_jobs,
    )  # fmt: skip
    importances = sorted(
        (
            {
                "feature": f.name,
                "label": f.label,
                "importance_mean": float(perm.importances_mean[j]),
                "importance_std": float(perm.importances_std[j]),
            }
            for j, f in enumerate(spec.features)
        ),
        key=lambda r: r["importance_mean"],
        reverse=True,
    )

    features = resolve_features(spec, X_train)
    metrics = {
        "disease": spec.id,
        "model": best_name,
        "model_display_name": best_row["display_name"],
        "threshold": threshold,
        "threshold_strategy": (
            "maximise Youden's J (sensitivity + specificity − 1)"
            if cfg.threshold_strategy == "youden"
            else f"maximise F{cfg.threshold_beta:g}"
        )
        + " on out-of-fold training predictions",
        "dataset": {
            **summary,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "test": {
            "at_tuned_threshold": test_tuned,
            "at_0_5": test_default,
            "roc_auc_95ci": list(ci),
        },
        "cross_validation": {k: v for k, v in best_row.items() if k.startswith("cv_")},
        "leaderboard": leaderboard,
        "feature_importance": importances,
        "config": asdict(cfg),
    }
    metrics = _jsonable(metrics)

    bundle = {
        "format": BUNDLE_FORMAT,
        "package_version": __version__,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "disease": spec.id,
        "name": spec.name,
        "description": spec.description,
        "positive_label": spec.positive_label,
        "negative_label": spec.negative_label,
        "source": spec.source,
        "model_name": best_name,
        "model_display_name": best_row["display_name"],
        "threshold": threshold,
        "features": features,
        "reference": _reference_values(spec, X_train),
        "examples": _pick_examples(spec, X_test, y_test, proba, threshold),
        "metrics": {
            "roc_auc": test_tuned["roc_auc"],
            "roc_auc_95ci": list(ci),
            "pr_auc": test_tuned["pr_auc"],
            "recall": test_tuned["recall"],
            "specificity": test_tuned["specificity"],
            "precision": test_tuned["precision"],
            "f1": test_tuned["f1"],
            "accuracy": test_tuned["accuracy"],
            "brier": test_tuned["brier"],
            "cv_roc_auc": best_row["cv_roc_auc_mean"],
            "test_rows": int(len(X_test)),
        },
        "pipeline": best,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models_dir / "model.joblib", compress=3)
    metadata = {k: v for k, v in bundle.items() if k != "pipeline"}
    (models_dir / "metadata.json").write_text(json.dumps(_jsonable(metadata), indent=2))
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(leaderboard).drop(columns="best_params").to_csv(
        reports_dir / "leaderboard.csv", index=False, float_format="%.4f"
    )

    if cfg.make_plots:
        labels = {r["model"]: r["display_name"] for r in leaderboard}
        colour = evaluation.model_color(best_name)
        evaluation.plot_model_comparison(
            leaderboard, f"{spec.name}: model comparison", figures_dir / "model_comparison.png"
        )
        evaluation.plot_roc_curves(
            {n: (y_test, p) for n, p in test_probas.items()}, labels,
            f"{spec.name}: ROC curves", figures_dir / "roc_curves.png",
        )  # fmt: skip
        evaluation.plot_precision_recall(
            y_test, proba, threshold, colour,
            f"{spec.name}: precision vs recall", figures_dir / "precision_recall.png",
        )  # fmt: skip
        evaluation.plot_confusion_matrix(
            test_tuned["confusion_matrix"], ("negative", "positive"),
            f"{spec.name}: confusion matrix", figures_dir / "confusion_matrix.png",
        )  # fmt: skip
        evaluation.plot_calibration(
            y_test, proba, colour, f"{spec.name}: calibration", figures_dir / "calibration.png"
        )
        evaluation.plot_feature_importance(
            importances, f"{spec.name}: what drives the prediction",
            figures_dir / "feature_importance.png",
        )  # fmt: skip

    reporting.write_model_card(spec, metrics, reports_dir / "model_card.md")
    elapsed = time.perf_counter() - started
    log.info(
        "%s: done in %.0fs | test ROC-AUC %.3f (95%% CI %.3f-%.3f) | recall %.3f | specificity %.3f",
        spec.id, elapsed, test_tuned["roc_auc"], *ci, test_tuned["recall"], test_tuned["specificity"],
    )  # fmt: skip
    return metrics


def train_all(
    cfg: TrainConfig | None = None,
    disease_ids: list[str] | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    data_dir: Path | None = None,
) -> list[dict]:
    ids = disease_ids or [s.id for s in list_specs()]
    results = [train_disease(i, cfg, models_dir, reports_dir, data_dir) for i in ids]
    # The summary covers every trained disease on disk, not just this run's.
    reporting.write_summary(reports_dir or config.reports_dir())
    return results
