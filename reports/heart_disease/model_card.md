# Model card — Heart Disease

> This tool is for educational and research purposes only. It is not a medical device and must not be used to diagnose, treat or rule out any disease. Always consult a qualified healthcare professional.

## Overview

Estimates the probability of coronary artery disease (≥50% narrowing of a major vessel on angiography) from demographics, symptoms, routine labs and an exercise stress test.

| | |
|---|---|
| **Deployed model** | Logistic Regression |
| **Output** | Probability of: heart disease likely |
| **Decision threshold** | 0.495 (maximise Youden's J (sensitivity + specificity − 1) on out-of-fold training predictions) |
| **Intended use** | Education, research and demonstrating ML for clinical risk screening |
| **Not intended for** | Diagnosis, treatment decisions or any use without clinician oversight |

## Data

- **Source:** [https://archive.ics.uci.edu/dataset/45/heart+disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Citation:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- **Size:** 303 patients, 13 input features, 45.9% positive
- **Split:** stratified 242 train / 61 test (test set used once, at the end)
- **Missing values:** 6 cells in the raw file, imputed inside the pipeline
- **Engineered features:** `pct_max_heart_rate`

## Performance on the held-out test set

| Metric | Tuned threshold (0.495) | Default threshold (0.5) |
|---|---|---|
| ROC-AUC | **0.958** (95% CI 0.897–0.996) | 0.958 |
| PR-AUC | 0.941 | 0.941 |
| Recall / sensitivity | **92.9%** | 92.9% |
| Specificity | 81.8% | 81.8% |
| Precision | 81.2% | 81.2% |
| F1-score | 0.867 | 0.867 |
| Accuracy | 86.9% | 86.9% |
| Matthews corr. | 0.745 | 0.745 |
| Brier score (lower is better) | 0.088 | 0.088 |

Confusion matrix at the tuned threshold: **26** true positives, **27** true
negatives, **6** false alarms and **2** missed cases out of 61 test patients.

## Model selection

Every family was tuned with randomised search (40 candidates ×
5-fold stratified CV) on the training set only. The family with the
best mean CV ROC-AUC was deployed; the test column is shown for transparency, not used to choose.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression **(selected)** | 0.909 ± 0.017 | 0.903 | 0.834 | 0.958 |
| SVM (RBF kernel) | 0.906 ± 0.020 | 0.907 | 0.807 | 0.961 |
| XGBoost | 0.903 ± 0.022 | 0.902 | 0.807 | 0.951 |
| Random Forest | 0.901 ± 0.022 | 0.901 | 0.788 | 0.950 |

Selected hyper-parameters:

| Parameter | Value |
|---|---|
| `C` | `0.3725` |
| `class_weight` | `balanced` |

## What drives the prediction

Permutation importance on the test set (model-agnostic):

1. **Major vessels coloured** — ROC-AUC drops by 0.092 when shuffled
2. **Chest pain type** — ROC-AUC drops by 0.031 when shuffled
3. **Thallium stress test** — ROC-AUC drops by 0.012 when shuffled
4. **Max heart rate achieved** — ROC-AUC drops by 0.011 when shuffled
5. **ST depression** — ROC-AUC drops by 0.011 when shuffled
6. **ST slope** — ROC-AUC drops by 0.010 when shuffled
7. **Exercise-induced angina** — ROC-AUC drops by 0.009 when shuffled
8. **Resting blood pressure** — ROC-AUC drops by 0.006 when shuffled

## Figures

| | |
|---|---|
| ![Model comparison](figures/model_comparison.png) | ![ROC curves](figures/roc_curves.png) |
| ![Precision-recall](figures/precision_recall.png) | ![Confusion matrix](figures/confusion_matrix.png) |
| ![Calibration](figures/calibration.png) | ![Feature importance](figures/feature_importance.png) |

## Limitations and ethical considerations

- Cleveland subset only (303 patients, 1981-1984); the population is mostly middle-aged men referred for angiography, so risk in the general population is overstated.
- 6 rows have missing values for major vessels / thalassemia; they are imputed inside the pipeline rather than dropped.
- The test set is small, so metrics carry real uncertainty — see the confidence interval above.
- The data are decades old and from a single source; performance on other hospitals,
  populations or measurement equipment is unknown and must be validated before any real use.
- Predictions reflect statistical association, not causation. Explanations shown by the app
  describe the model's behaviour, not the patient's biology.
- The decision threshold trades sensitivity (catching disease) against specificity (avoiding
  false alarms). A real screening deployment would set it with clinicians, based on the cost of
  each kind of error; the probability itself is always returned alongside the yes/no flag.
