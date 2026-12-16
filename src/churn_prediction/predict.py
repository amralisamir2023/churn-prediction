from pathlib import Path
import mlflow
import structlog

from churn_prediction import config
from churn_prediction.logger import configure_logging
from churn_prediction.schemas import Customer

log = structlog.get_logger()


def load_model(path: Path = config.MODEL_DIR):
    """Load the exported MLflow scikit-learn model from the local model/ folder."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run `uv run export` first."
        )
    log.info("loading_model", path=str(path))
    return mlflow.sklearn.load_model(str(path))


def predict(model, customer: Customer) -> float:
    """Predict churn probability for a validated Customer instance."""
    customer_dict = customer.model_dump()
    return float(model.predict_proba([customer_dict])[0, 1])


def main() -> None:
    """Run a sample CLI prediction using the exported champion model."""
    configure_logging()
    model = load_model()
    customer = Customer(
        gender="female",
        seniorcitizen=0,
        partner="yes",
        dependents="no",
        phoneservice="no",
        multiplelines="no_phone_service",
        internetservice="dsl",
        onlinesecurity="no",
        onlinebackup="no",
        deviceprotection="no",
        techsupport="no",
        streamingtv="no",
        streamingmovies="no",
        contract="month-to-month",
        paperlessbilling="yes",
        paymentmethod="electronic_check",
        tenure=1,
        monthlycharges=24.8,
        totalcharges=24.8,
    )
    probability = predict(model, customer)
    log.info(
        "prediction_made",
        churn_probability=round(probability, 4),
    )


if __name__ == "__main__":
    main()
