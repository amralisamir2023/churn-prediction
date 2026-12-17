# Model comparison

Generated on 2026-12-17 from the MLflow experiment `churn-prediction` (9 runs). Best accuracy first.

| Rank | Model | C | max_depth | Accuracy | ROC AUC |
| ---: | --- | --- | --- | ---: | ---: |
| 1 | random_forest | - | 8 | 0.8055 | 0.8428 |
| 2 | logistic_regression | 0.1 | - | 0.8020 | 0.8428 |
| 3 | logistic_regression | 0.01 | - | 0.8020 | 0.8428 |
| 4 | logistic_regression | 1.0 | - | 0.8013 | 0.8422 |
| 5 | random_forest | - | 5 | 0.7942 | 0.8398 |
| 6 | decision_tree | - | 6 | 0.7928 | 0.8351 |
| 7 | decision_tree | - | 3 | 0.7821 | 0.8183 |
| 8 | random_forest | - | None | 0.7779 | 0.8214 |
| 9 | decision_tree | - | None | 0.7225 | 0.6508 |

**Champion:** `random_forest` with accuracy 0.8055 and ROC AUC 0.8428.
