# Model card — Diabetes

> This tool is for educational and research purposes only. It is not a medical device and must not be used to diagnose, treat or rule out any disease. Always consult a qualified healthcare professional.

## Overview

Estimates the probability of type 2 diabetes (WHO criteria) from pregnancy history, an oral glucose tolerance test, body measurements and family history.

| | |
|---|---|
| **Deployed model** | SVM (RBF kernel) |
| **Output** | Probability of: diabetes likely |
| **Decision threshold** | 0.381 (maximise Youden's J (sensitivity + specificity − 1) on out-of-fold training predictions) |
| **Intended use** | Education, research and demonstrating ML for clinical risk screening |
| **Not intended for** | Diagnosis, treatment decisions or any use without clinician oversight |

## Data

- **Source:** [https://www.openml.org/d/37](https://www.openml.org/d/37)
- **Citation:** Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proc. Symposium on Computer Applications in Medical Care, 261-265.
- **Size:** 768 patients, 8 input features, 34.9% positive
- **Split:** stratified 614 train / 154 test (test set used once, at the end)
- **Missing values:** 652 cells in the raw file, imputed inside the pipeline
- **Engineered features:** none

## Performance on the held-out test set

| Metric | Tuned threshold (0.381) | Default threshold (0.5) |
|---|---|---|
| ROC-AUC | **0.815** (95% CI 0.746–0.876) | 0.815 |
| PR-AUC | 0.693 | 0.693 |
| Recall / sensitivity | **70.4%** | 48.1% |
| Specificity | 76.0% | 82.0% |
| Precision | 61.3% | 59.1% |
| F1-score | 0.655 | 0.531 |
| Accuracy | 74.0% | 70.1% |
| Matthews corr. | 0.451 | 0.318 |
| Brier score (lower is better) | 0.170 | 0.170 |

Confusion matrix at the tuned threshold: **38** true positives, **76** true
negatives, **24** false alarms and **16** missed cases out of 154 test patients.

## Model selection

Every family was tuned with randomised search (40 candidates ×
5-fold stratified CV) on the training set only. The family with the
best mean CV ROC-AUC was deployed; the test column is shown for transparency, not used to choose.

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Test ROC-AUC |
|---|---|---|---|---|
| SVM (RBF kernel) **(selected)** | 0.849 ± 0.010 | 0.748 | 0.655 | 0.815 |
| Logistic Regression | 0.845 ± 0.013 | 0.746 | 0.676 | 0.810 |
| XGBoost | 0.841 ± 0.010 | 0.740 | 0.629 | 0.824 |
| Random Forest | 0.841 ± 0.019 | 0.741 | 0.616 | 0.807 |

Selected hyper-parameters:

| Parameter | Value |
|---|---|
| `estimator__C` | `4.468` |
| `estimator__class_weight` | `balanced` |
| `estimator__gamma` | `0.005019` |

## What drives the prediction

Permutation importance on the test set (model-agnostic):

1. **Plasma glucose** — ROC-AUC drops by 0.146 when shuffled
2. **Body mass index** — ROC-AUC drops by 0.027 when shuffled
3. **Pregnancies** — ROC-AUC drops by 0.023 when shuffled
4. **Age** — ROC-AUC drops by 0.014 when shuffled
5. **Diabetes pedigree function** — ROC-AUC drops by 0.014 when shuffled
6. **Triceps skinfold** — ROC-AUC drops by 0.003 when shuffled
7. **Serum insulin** — ROC-AUC drops by 0.001 when shuffled
8. **Diastolic blood pressure** — ROC-AUC drops by -0.003 when shuffled

## Figures

| | |
|---|---|
| ![Model comparison](figures/model_comparison.png) | ![ROC curves](figures/roc_curves.png) |
| ![Precision-recall](figures/precision_recall.png) | ![Confusion matrix](figures/confusion_matrix.png) |
| ![Calibration](figures/calibration.png) | ![Feature importance](figures/feature_importance.png) |

## Limitations and ethical considerations

- All 768 patients are Pima Indian women aged 21 or older; the model should not be assumed to transfer to men, children or other populations.
- Zeros in glucose, blood pressure, skin thickness, insulin and BMI are treated as missing measurements (insulin is missing for ~49% of patients).
- The test set is small, so metrics carry real uncertainty — see the confidence interval above.
- The data are decades old and from a single source; performance on other hospitals,
  populations or measurement equipment is unknown and must be validated before any real use.
- Predictions reflect statistical association, not causation. Explanations shown by the app
  describe the model's behaviour, not the patient's biology.
- The decision threshold trades sensitivity (catching disease) against specificity (avoiding
  false alarms). A real screening deployment would set it with clinicians, based on the cost of
  each kind of error; the probability itself is always returned alongside the yes/no flag.
