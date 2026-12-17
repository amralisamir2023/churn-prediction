# Model comparison

Generated on 2026-12-17 from the MLflow experiment `churn-prediction` (9 runs). Best accuracy first.

| Rank | Model | C | max_depth | Accuracy | ROC AUC |
| ---: | --- | --- | --- | ---: | ---: |
| 1 | logistic_regression | 1.0 | - | 0.8776 | 0.7909 |
| 2 | logistic_regression | 0.1 | - | 0.8707 | 0.7936 |
| 3 | logistic_regression | 0.01 | - | 0.8503 | 0.7722 |
| 4 | random_forest | - | 8 | 0.8435 | 0.8164 |
| 5 | random_forest | - | None | 0.8401 | 0.8018 |
| 6 | random_forest | - | 5 | 0.8401 | 0.7976 |
| 7 | decision_tree | - | 3 | 0.8333 | 0.7297 |
| 8 | decision_tree | - | 6 | 0.8163 | 0.6496 |
| 9 | decision_tree | - | None | 0.8095 | 0.6196 |

**Champion:** `logistic_regression` with accuracy 0.8776 and ROC AUC 0.7909.
