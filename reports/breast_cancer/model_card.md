# Model card — Breast Cancer

> This tool is for educational and research purposes only. It is not a medical device and must not be used to diagnose, treat or rule out any disease. Always consult a qualified healthcare professional.

## Overview

Classifies a breast mass as malignant or benign from 30 measurements of cell nuclei in a digitised fine-needle aspirate (FNA) image.

| | |
|---|---|
| **Deployed model** | Logistic Regression |
| **Output** | Probability of: malignant (cancer likely) |
| **Decision threshold** | 0.304 (maximise Youden's J (sensitivity + specificity − 1) on out-of-fold training predictions) |
| **Intended use** | Education, research and demonstrating ML for clinical risk screening |
| **Not intended for** | Diagnosis, treatment decisions or any use without clinician oversight |

## Data

- **Source:** [https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **Citation:** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- **Size:** 569 patients, 30 input features, 37.3% positive
- **Split:** stratified 455 train / 114 test (test set used once, at the end)
- **Missing values:** 0 cells in the raw file, imputed inside the pipeline
- **Engineered features:** none

## Performance on the held-out test set

| Metric | Tuned threshold (0.304) | Default threshold (0.5) |
|---|---|---|
| ROC-AUC | **0.996** (95% CI 0.986–1.000) | 0.996 |
| PR-AUC | 0.994 | 0.994 |
| Recall / sensitivity | **97.6%** | 92.9% |
| Specificity | 98.6% | 98.6% |
| Precision | 97.6% | 97.5% |
| F1-score | 0.976 | 0.951 |
| Accuracy | 98.2% | 96.5% |
| Matthews corr. | 0.962 | 0.925 |
| Brier score (lower is better) | 0.021 | 0.021 |

Confusion matrix at the tuned threshold: **41** true positives, **71** true
negatives, **1** false alarms and **1** missed cases out of 114 test patients.

## Model selection

Every family was tuned with randomised search (40 candidates ×
5-fold stratified CV) on the training set only. The family with the
best mean CV ROC-AUC was deployed; the test column is shown for transparency, not used to choose.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression **(selected)** | 0.996 ± 0.005 | 0.995 | 0.964 | 0.996 |
| SVM (RBF kernel) | 0.995 ± 0.006 | 0.995 | 0.958 | 0.997 |
| XGBoost | 0.995 ± 0.005 | 0.993 | 0.955 | 0.990 |
| Random Forest | 0.989 ± 0.005 | 0.987 | 0.939 | 0.997 |

Selected hyper-parameters:

| Parameter | Value |
|---|---|
| `C` | `0.9847` |
| `class_weight` | `None` |

## What drives the prediction

Permutation importance on the test set (model-agnostic):

1. **Symmetry (worst)** — ROC-AUC drops by 0.010 when shuffled
2. **Texture (worst)** — ROC-AUC drops by 0.009 when shuffled
3. **Concavity (worst)** — ROC-AUC drops by 0.008 when shuffled
4. **Concave points (worst)** — ROC-AUC drops by 0.003 when shuffled
5. **Concave points (mean)** — ROC-AUC drops by 0.003 when shuffled
6. **Concavity (mean)** — ROC-AUC drops by 0.003 when shuffled
7. **Radius (worst)** — ROC-AUC drops by 0.002 when shuffled
8. **Area (worst)** — ROC-AUC drops by 0.002 when shuffled

## Figures

| | |
|---|---|
| ![Model comparison](figures/model_comparison.png) | ![ROC curves](figures/roc_curves.png) |
| ![Precision-recall](figures/precision_recall.png) | ![Confusion matrix](figures/confusion_matrix.png) |
| ![Calibration](figures/calibration.png) | ![Feature importance](figures/feature_importance.png) |

## Limitations and ethical considerations

- Inputs are image-analysis measurements, not something a patient can self-report; the model is a decision aid for interpreting FNA cytology.
- Many of the 30 features are strongly correlated (radius, perimeter and area), so per-feature importances should be read as a group.
- The test set is small, so metrics carry real uncertainty — see the confidence interval above.
- The data are decades old and from a single source; performance on other hospitals,
  populations or measurement equipment is unknown and must be validated before any real use.
- Predictions reflect statistical association, not causation. Explanations shown by the app
  describe the model's behaviour, not the patient's biology.
- The decision threshold trades sensitivity (catching disease) against specificity (avoiding
  false alarms). A real screening deployment would set it with clinicians, based on the cost of
  each kind of error; the probability itself is always returned alongside the yes/no flag.
