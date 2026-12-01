"""Metrics, decision-threshold selection and evaluation figures."""

from __future__ import annotations

from pathlib import Path

# Figures are built with matplotlib's object-oriented API (no pyplot), so they
# render headless on servers/CI without touching the global backend — and a
# notebook that imports this module keeps its inline plots.
import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-free (ranking) and threshold-dependent (decision) metrics."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
    }


def bootstrap_ci(y_true, proba, metric=roc_auc_score, n_boot: int = 1000, seed: int = 0):
    """95% percentile bootstrap confidence interval for a ranking metric.

    Test sets of a few hundred patients give noisy point estimates; the interval
    makes that uncertainty explicit instead of over-selling a single number.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


THRESHOLD_STRATEGIES = ("youden", "fbeta")


def choose_threshold(y_true, proba, strategy: str = "youden", beta: float = 2.0) -> float:
    """Pick the probability cut-off that turns a risk score into a yes/no flag.

    * ``youden`` — maximise Youden's J = sensitivity + specificity − 1, the
      standard criterion for diagnostic tests in medicine.
    * ``fbeta`` — maximise the F-beta score; beta=2 weighs recall twice as much
      as precision (catch more patients, accept more false alarms).

    Call this on *out-of-fold training* predictions only — never on the test
    set — so the reported test metrics stay unbiased.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if strategy == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, proba)
        j = tpr - fpr
        best = float(thresholds[int(np.argmax(j[1:])) + 1])  # index 0 is the +inf sentinel
    elif strategy == "fbeta":
        precision, recall, thresholds = precision_recall_curve(y_true, proba)
        precision, recall = precision[:-1], recall[:-1]
        b2 = beta**2
        denom = b2 * precision + recall
        fbeta = np.divide(
            (1 + b2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0
        )
        best = float(thresholds[int(np.argmax(fbeta))])
    else:
        raise ValueError(f"Unknown threshold strategy '{strategy}'; use {THRESHOLD_STRATEGIES}")
    return float(np.clip(best, 0.01, 0.99))


# --------------------------------------------------------------------------- #
# Figures — a quiet, consistent style: thin marks, hairline grid, text in ink
# colours (never the series colour) and one fixed colour per model everywhere.
# --------------------------------------------------------------------------- #

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

MODEL_ORDER = ["logistic_regression", "svm", "random_forest", "xgboost", "gradient_boosting"]
# Colour follows the model, never its rank — identical across every figure.
# gradient_boosting only appears as XGBoost's stand-in, so it shares that slot.
_MODEL_COLORS = {
    "logistic_regression": SERIES[0],
    "svm": SERIES[1],
    "random_forest": SERIES[2],
    "xgboost": SERIES[3],
    "gradient_boosting": SERIES[3],
}


def model_color(name: str) -> str:
    return _MODEL_COLORS.get(name, SERIES[4])


def _style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_2,
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return path


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def plot_model_comparison(leaderboard: list[dict], title: str, path: Path) -> Path:
    _style()
    rows = sorted(leaderboard, key=lambda r: r["cv_roc_auc_mean"])
    fig = Figure(figsize=(7, 0.55 * len(rows) + 1.6))
    ax = fig.subplots()
    y = np.arange(len(rows))
    means = np.array([r["cv_roc_auc_mean"] for r in rows])
    stds = np.array([r["cv_roc_auc_std"] for r in rows])
    # Dot + whisker rather than bars: the axis does not start at zero, and a
    # truncated bar would exaggerate differences that are within the noise.
    for yi, r in enumerate(rows):
        colour = model_color(r["model"])
        ax.plot(
            [means[yi] - stds[yi], means[yi] + stds[yi]],
            [yi, yi],
            color=colour,
            linewidth=2,
            alpha=0.45,
            zorder=2,
        )
        ax.scatter([means[yi]], [yi], s=80, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3)
    span = max(float((means + stds).max() - (means - stds).min()), 0.01)
    for yi, (m, s) in enumerate(zip(means, stds, strict=True)):
        ax.text(m + s + span * 0.04, yi, f"{m:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [r["display_name"] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim((means - stds).min() - span * 0.15, min(1.0, (means + stds).max() + span * 0.3))
    ax.set_xlabel("ROC-AUC (5-fold cross-validation, mean ± 1 sd)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, pad=22)
    _subtitle(ax, "Tuned with randomised search; the best model is deployed")
    return _save(fig, path)


def plot_roc_curves(curves: dict[str, tuple], labels: dict[str, str], title: str, path: Path):
    _style()
    fig = Figure(figsize=(5.6, 5.2))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
    for name in sorted(curves, key=lambda n: MODEL_ORDER.index(n) if n in MODEL_ORDER else 99):
        y_true, proba = curves[name]
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(
            fpr, tpr, color=model_color(name), label=f"{labels[name]}  (AUC {auc:.3f})", zorder=2
        )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.legend(loc="lower right")
    ax.set_title(title, pad=22)
    _subtitle(ax, "Held-out test set · grey diagonal = random guessing")
    return _save(fig, path)


def plot_precision_recall(y_true, proba, threshold: float, color: str, title: str, path: Path):
    _style()
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    fig = Figure(figsize=(5.6, 5.0))
    ax = fig.subplots()
    base = float(np.mean(y_true))
    ax.axhline(base, color=AXIS, linewidth=1, zorder=1)
    ax.text(0.01, base + 0.015, f"prevalence {base:.0%}", color=MUTED, fontsize=8)
    ax.plot(recall, precision, color=color, zorder=2, drawstyle="steps-post")
    idx = int(np.argmin(np.abs(thresholds - threshold)))
    ax.scatter(
        [recall[idx]], [precision[idx]], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3
    )
    ax.annotate(
        f"operating point (t = {threshold:.2f})\nrecall {recall[idx]:.2f} · precision {precision[idx]:.2f}",
        (recall[idx], precision[idx]),
        xytext=(-12, -34),
        textcoords="offset points",
        ha="right",
        color=INK_2,
        fontsize=8.5,
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Recall (share of sick patients caught)")
    ax.set_ylabel("Precision (share of alerts that are correct)")
    ax.set_title(title, pad=22)
    _subtitle(ax, f"Deployed model · PR-AUC {average_precision_score(y_true, proba):.3f}")
    return _save(fig, path)


def plot_confusion_matrix(cm: dict, labels: tuple[str, str], title: str, path: Path) -> Path:
    _style()
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig = Figure(figsize=(5.0, 4.4))
    ax = fig.subplots()
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    total = matrix.sum()
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            dark_fill = value > matrix.max() * 0.45
            colour = "#ffffff" if dark_fill else INK
            ax.text(
                j,
                i - 0.08,
                f"{value}",
                ha="center",
                va="center",
                fontsize=20,
                fontweight="bold",
                color=colour,
            )
            ax.text(
                j,
                i + 0.2,
                f"{names[i][j]} · {value / total:.0%}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=colour,
            )
    ax.set_xticks([0, 1], [f"Predicted\n{labels[0]}", f"Predicted\n{labels[1]}"])
    ax.set_yticks([0, 1], [f"Actual\n{labels[0]}", f"Actual\n{labels[1]}"])
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=22)
    _subtitle(ax, "Held-out test set at the tuned decision threshold")
    return _save(fig, path)


def plot_calibration(y_true, proba, color: str, title: str, path: Path) -> Path:
    _style()
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=8, strategy="quantile")
    fig = Figure(figsize=(5.4, 5.0))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
    ax.plot(
        mean_pred,
        frac_pos,
        color=color,
        marker="o",
        markersize=7,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        zorder=2,
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed share with the disease")
    ax.set_title(title, pad=22)
    _subtitle(
        ax,
        f"Closer to the diagonal = more trustworthy probabilities · Brier {brier_score_loss(y_true, proba):.3f}",
    )
    return _save(fig, path)


def plot_feature_importance(importances: list[dict], title: str, path: Path, top: int = 15):
    _style()
    rows = sorted(importances, key=lambda r: r["importance_mean"], reverse=True)[:top][::-1]
    fig = Figure(figsize=(7, 0.36 * len(rows) + 1.5))
    ax = fig.subplots()
    y = np.arange(len(rows))
    means = np.array([r["importance_mean"] for r in rows])
    stds = np.array([r["importance_std"] for r in rows])
    ax.barh(y, means, height=0.55, color=SERIES[0], zorder=2)
    ax.errorbar(means, y, xerr=stds, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2.5, zorder=3)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, pad=22)
    _subtitle(ax, "Permutation importance (20 repeats, mean ± 1 sd) — model-agnostic")
    return _save(fig, path)
