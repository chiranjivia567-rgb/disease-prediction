"""Human-readable reports: a model card per disease and a cross-disease summary."""

from __future__ import annotations

import json
from pathlib import Path

from disease_prediction import DISCLAIMER
from disease_prediction.registry import DiseaseSpec, get_spec, list_specs


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _f(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def write_model_card(spec: DiseaseSpec, metrics: dict, path: Path) -> Path:
    t = metrics["test"]["at_tuned_threshold"]
    d = metrics["test"]["at_0_5"]
    ci = metrics["test"]["roc_auc_95ci"]
    cm = t["confusion_matrix"]
    data = metrics["dataset"]
    best = next(r for r in metrics["leaderboard"] if r["model"] == metrics["model"])
    engineered = ", ".join(f"`{f}`" for f in spec.engineered_features) or "none"

    leaderboard_rows = "\n".join(
        f"| {r['display_name']}{' **(selected)**' if r['model'] == metrics['model'] else ''} "
        f"| {_f(r['cv_roc_auc_mean'])} ± {_f(r['cv_roc_auc_std'])} | {_f(r['cv_pr_auc_mean'])} "
        f"| {_f(r['cv_f1_mean'])} | {_f(r['test_roc_auc'])} |"
        for r in sorted(metrics["leaderboard"], key=lambda r: -r["cv_roc_auc_mean"])
    )
    top_features = "\n".join(
        f"{i}. **{r['label']}** — ROC-AUC drops by {r['importance_mean']:.3f} when shuffled"
        for i, r in enumerate(metrics["feature_importance"][:8], start=1)
    )
    params = "\n".join(
        f"| `{k}` | `{f'{v:.4g}' if isinstance(v, float) else v}` |"
        for k, v in best["best_params"].items()
    )
    notes = "\n".join(f"- {n}" for n in spec.notes)

    card = f"""# Model card — {spec.name}

> {DISCLAIMER}

## Overview

{spec.description}

| | |
|---|---|
| **Deployed model** | {metrics["model_display_name"]} |
| **Output** | Probability of: {spec.positive_label.lower()} |
| **Decision threshold** | {metrics["threshold"]:.3f} ({metrics["threshold_strategy"]}) |
| **Intended use** | Education, research and demonstrating ML for clinical risk screening |
| **Not intended for** | Diagnosis, treatment decisions or any use without clinician oversight |

## Data

- **Source:** [{spec.source}]({spec.source})
- **Citation:** {spec.citation}
- **Size:** {data["rows"]} patients, {data["features"]} input features, {_pct(data["positive_rate"])} positive
- **Split:** stratified {data["train_rows"]} train / {data["test_rows"]} test (test set used once, at the end)
- **Missing values:** {data["missing_cells"]} cells in the raw file, imputed inside the pipeline
- **Engineered features:** {engineered}

## Performance on the held-out test set

| Metric | Tuned threshold ({t["threshold"]:.3f}) | Default threshold (0.5) |
|---|---|---|
| ROC-AUC | **{_f(t["roc_auc"])}** (95% CI {_f(ci[0])}–{_f(ci[1])}) | {_f(d["roc_auc"])} |
| PR-AUC | {_f(t["pr_auc"])} | {_f(d["pr_auc"])} |
| Recall / sensitivity | **{_pct(t["recall"])}** | {_pct(d["recall"])} |
| Specificity | {_pct(t["specificity"])} | {_pct(d["specificity"])} |
| Precision | {_pct(t["precision"])} | {_pct(d["precision"])} |
| F1-score | {_f(t["f1"])} | {_f(d["f1"])} |
| Accuracy | {_pct(t["accuracy"])} | {_pct(d["accuracy"])} |
| Matthews corr. | {_f(t["mcc"])} | {_f(d["mcc"])} |
| Brier score (lower is better) | {_f(t["brier"])} | {_f(d["brier"])} |

Confusion matrix at the tuned threshold: **{cm["tp"]}** true positives, **{cm["tn"]}** true
negatives, **{cm["fp"]}** false alarms and **{cm["fn"]}** missed cases out of {t["n"]} test patients.

## Model selection

Every family was tuned with randomised search ({metrics["config"]["n_iter"]} candidates ×
{metrics["config"]["cv_folds"]}-fold stratified CV) on the training set only. The family with the
best mean CV ROC-AUC was deployed; the test column is shown for transparency, not used to choose.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Test ROC-AUC |
|---|---|---|---|---|
{leaderboard_rows}

Selected hyper-parameters:

| Parameter | Value |
|---|---|
{params}

## What drives the prediction

Permutation importance on the test set (model-agnostic):

{top_features}

## Figures

| | |
|---|---|
| ![Model comparison](figures/model_comparison.png) | ![ROC curves](figures/roc_curves.png) |
| ![Precision-recall](figures/precision_recall.png) | ![Confusion matrix](figures/confusion_matrix.png) |
| ![Calibration](figures/calibration.png) | ![Feature importance](figures/feature_importance.png) |

## Limitations and ethical considerations

{notes}
- The test set is small, so metrics carry real uncertainty — see the confidence interval above.
- The data are decades old and from a single source; performance on other hospitals,
  populations or measurement equipment is unknown and must be validated before any real use.
- Predictions reflect statistical association, not causation. Explanations shown by the app
  describe the model's behaviour, not the patient's biology.
- The decision threshold trades sensitivity (catching disease) against specificity (avoiding
  false alarms). A real screening deployment would set it with clinicians, based on the cost of
  each kind of error; the probability itself is always returned alongside the yes/no flag.
"""
    path.write_text(card)
    return path


def write_summary(reports_root: Path) -> Path:
    """Cross-disease results table built from every ``*/metrics.json`` on disk."""
    rows = []
    order = [s.id for s in list_specs()]
    paths = sorted(
        reports_root.glob("*/metrics.json"),
        key=lambda p: (order.index(p.parent.name) if p.parent.name in order else 99, p.parent.name),
    )
    for metrics_path in paths:
        m = json.loads(metrics_path.read_text())
        t = m["test"]["at_tuned_threshold"]
        ci = m["test"]["roc_auc_95ci"]
        try:
            name = get_spec(m["disease"]).name
        except KeyError:
            name = m["disease"]
        rows.append(
            f"| [{name}]({m['disease']}/model_card.md) | {m['model_display_name']} "
            f"| **{_f(t['roc_auc'])}** ({_f(ci[0])}–{_f(ci[1])}) | {_pct(t['recall'])} "
            f"| {_pct(t['specificity'])} | {_f(t['f1'])} | {_pct(t['accuracy'])} |"
        )
    table = "\n".join(rows)
    text = f"""# Results summary

Held-out test-set performance of the deployed model for each disease, at its tuned
decision threshold. ROC-AUC is shown with its 95% bootstrap confidence interval.

| Disease | Model | ROC-AUC (95% CI) | Recall | Specificity | F1 | Accuracy |
|---|---|---|---|---|---|---|
{table}

Regenerate with `make train`. Each disease folder holds a model card, metrics JSON,
the model leaderboard and evaluation figures.
"""
    path = reports_root / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
