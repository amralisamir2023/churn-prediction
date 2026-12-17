import mlflow
import pandas as pd
import structlog
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.tree import DecisionTreeClassifier

from churn_prediction import config
from churn_prediction.data import clean_data, load_data
from churn_prediction.logger import configure_logging

log = structlog.get_logger()


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cleaned dataset into reproducible train and validation sets."""
    return train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df[config.TARGET],
    )


def to_dicts(df: pd.DataFrame) -> list[dict]:
    """Convert selected categorical and numerical columns to record dicts."""
    return df[config.CATEGORICAL + config.NUMERICAL].to_dict(
        orient="records"
    )


def train_model(df_train: pd.DataFrame, model) -> Pipeline:
    """Build and fit a DictVectorizer + classifier pipeline."""
    pipeline = make_pipeline(
        DictVectorizer(sparse=False),
        model,
    )
    pipeline.fit(
        to_dicts(df_train),
        df_train[config.TARGET].values,
    )
    return pipeline


def evaluate(pipeline: Pipeline, df_val: pd.DataFrame) -> tuple[float, float]:
    """Evaluate validation accuracy (at threshold) and ROC AUC."""
    y_val = df_val[config.TARGET].values
    y_pred = pipeline.predict_proba(to_dicts(df_val))[:, 1]
    churn_decision = y_pred >= config.THRESHOLD
    accuracy = float(accuracy_score(y_val, churn_decision))
    roc_auc = float(roc_auc_score(y_val, y_pred))
    return accuracy, roc_auc


def run_experiment(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    model,
    params: dict,
) -> None:
    """Train, evaluate, and log a single experiment run to MLflow."""
    hyper = "_".join(f"{k}={v}" for k, v in params.items() if k != "model")
    with mlflow.start_run(run_name=f"{params['model']}_{hyper}"):
        pipeline = train_model(df_train, model)
        accuracy, roc_auc = evaluate(pipeline, df_val)

        mlflow.log_params(params)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        log.info(
            "run_logged",
            **params,
            accuracy=round(accuracy, 4),
            roc_auc=round(roc_auc, 4),
        )


def main() -> None:
    """Run experiment tracking across Logistic Regression, Decision Tree, and Random Forest."""
    configure_logging()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    df = clean_data(load_data())
    df_train, df_val = split_data(df)
    log.info(
        "data_split",
        train_rows=len(df_train),
        val_rows=len(df_val),
    )

    # Model 1: Logistic Regression
    for c_val in config.C_VALUES:
        model = LogisticRegression(solver="liblinear", C=c_val)
        params = {"model": "logistic_regression", "C": c_val}
        run_experiment(df_train, df_val, model, params)

    # Model 2: Decision Tree
    for max_depth in config.MAX_DEPTHS:
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=config.RANDOM_STATE,
        )
        params = {"model": "decision_tree", "max_depth": max_depth}
        run_experiment(df_train, df_val, model, params)

    # Model 3: Random Forest
    for max_depth in config.RF_MAX_DEPTHS:
        model = RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            max_depth=max_depth,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        params = {
            "model": "random_forest",
            "n_estimators": config.RF_N_ESTIMATORS,
            "max_depth": max_depth,
        }
        run_experiment(df_train, df_val, model, params)


if __name__ == "__main__":
    main()
