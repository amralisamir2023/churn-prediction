from pathlib import Path
import mlflow
import structlog

from churn_prediction import config
from churn_prediction.logger import configure_logging
from churn_prediction.schemas import Employee

log = structlog.get_logger()


def load_model(path: Path = config.MODEL_DIR):
    """Load the exported MLflow scikit-learn model from the local model/ folder."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run `uv run export` first."
        )
    log.info("loading_model", path=str(path))
    return mlflow.sklearn.load_model(str(path))


def predict(model, employee: Employee) -> float:
    """Predict churn probability for a validated Employee instance."""
    employee_dict = employee.model_dump()
    return float(model.predict_proba([employee_dict])[0, 1])


def main() -> None:
    """Run a sample CLI prediction using the exported champion model."""
    configure_logging()
    model = load_model()
    employee = Employee(
        businesstravel="travel_frequently",
        department="sales",
        educationfield="marketing",
        gender="male",
        jobrole="sales_representative",
        maritalstatus="single",
        overtime="yes",
        age=29,
        distancefromhome=10,
        joblevel=1,
        monthlyincome=2400,
        numcompaniesworked=3,
        stockoptionlevel=0,
        totalworkingyears=5,
        yearsatcompany=1,
        yearssincelastpromotion=0,
        environmentsatisfaction=2,
        jobsatisfaction=2,
        worklifebalance=2,
    )
    probability = predict(model, employee)
    log.info(
        "prediction_made",
        churn_probability=round(probability, 4),
    )


if __name__ == "__main__":
    main()
