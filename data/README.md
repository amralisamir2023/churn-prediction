# data/

The dataset is already here:

```
data/IBM-HR-Attrition.csv
```

It is the IBM HR Analytics Employee Attrition & Performance dataset (a fictional dataset created by IBM data scientists),
taken from [OpenML dataset 43696](https://www.openml.org/d/43696) and saved as CSV. It has 1,470 rows and 35 columns.
The column `Attrition` (Yes/No) is the target: 237 employees left (16.1%). The code uses 19 of the 35 columns
(see `NUMERICAL` and `CATEGORICAL` in `src/churn_prediction/config.py`). `EmployeeNumber` is only an ID, and
`EmployeeCount`, `Over18` and `StandardHours` have a single value, so they are not used.

Expected path is set in `src/churn_prediction/config.py` (`DATA_PATH`).
