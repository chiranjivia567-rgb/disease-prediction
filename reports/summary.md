# Results summary

Held-out test-set performance of the deployed model for each disease, at its tuned
decision threshold. ROC-AUC is shown with its 95% bootstrap confidence interval.

| Disease | Model | ROC-AUC (95% CI) | Recall | Specificity | F1 | Accuracy |
|---|---|---|---|---|---|---|
| [Heart Disease](heart_disease/model_card.md) | Logistic Regression | **0.958** (0.897–0.996) | 92.9% | 81.8% | 0.867 | 86.9% |
| [Diabetes](diabetes/model_card.md) | SVM (RBF kernel) | **0.815** (0.746–0.876) | 70.4% | 76.0% | 0.655 | 74.0% |
| [Breast Cancer](breast_cancer/model_card.md) | Logistic Regression | **0.996** (0.986–1.000) | 97.6% | 98.6% | 0.976 | 98.2% |

Regenerate with `make train`. Each disease folder holds a model card, metrics JSON,
the model leaderboard and evaluation figures.
