import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from churn_prediction import config
from churn_prediction.data import clean_data
from churn_prediction.schemas import Customer
from churn_prediction.train import evaluate, split_data, train_model


VALID_CUSTOMER = {
    "gender": "female",
    "seniorcitizen": 0,
    "partner": "yes",
    "dependents": "no",
    "phoneservice": "no",
    "multiplelines": "no_phone_service",
    "internetservice": "dsl",
    "onlinesecurity": "no",
    "onlinebackup": "no",
    "deviceprotection": "no",
    "techsupport": "no",
    "streamingtv": "no",
    "streamingmovies": "no",
    "contract": "month-to-month",
    "paperlessbilling": "yes",
    "paymentmethod": "electronic_check",
    "tenure": 1,
    "monthlycharges": 24.8,
    "totalcharges": 24.8,
}


def test_clean_data_normalizes_and_coerces():
    raw = pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B"],
            "gender": ["Female", "Male"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [0, 12],
            "PhoneService": ["No", "Yes"],
            "MultipleLines": ["No phone service", "Yes"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["No", "Yes"],
            "OnlineBackup": ["Yes", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [29.85, 70.0],
            "TotalCharges": [" ", "840.0"],
            "Churn": ["No", "Yes"],
        }
    )
    cleaned = clean_data(raw)
    assert "monthlycharges" in cleaned.columns
    assert cleaned["contract"].tolist() == ["month-to-month", "one_year"]
    assert cleaned["totalcharges"].tolist() == [0.0, 840.0]
    assert cleaned["churn"].tolist() == [0, 1]


def test_customer_schema_validation():
    customer = Customer(**VALID_CUSTOMER)
    assert customer.tenure == 1

    bad_contract = {**VALID_CUSTOMER, "contract": "monthly"}
    with pytest.raises(ValidationError):
        Customer(**bad_contract)

    bad_tenure = {**VALID_CUSTOMER, "tenure": -5}
    with pytest.raises(ValidationError):
        Customer(**bad_tenure)

    bad_charges = {**VALID_CUSTOMER, "monthlycharges": 0}
    with pytest.raises(ValidationError):
        Customer(**bad_charges)


def test_three_models_train_and_evaluate():
    raw = pd.DataFrame([VALID_CUSTOMER | {"churn": 1 if i % 3 == 0 else 0} for i in range(30)])
    df_train, df_val = split_data(raw)

    models = [
        LogisticRegression(solver="liblinear", C=1.0),
        DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE),
        RandomForestClassifier(n_estimators=10, max_depth=3, random_state=config.RANDOM_STATE),
    ]
    for model in models:
        pipeline = train_model(df_train, model)
        acc, auc = evaluate(pipeline, df_val)
        assert 0.0 <= acc <= 1.0
        assert 0.0 <= auc <= 1.0


def test_api_endpoints_with_exported_model():
    if not config.MODEL_DIR.exists():
        pytest.skip("Exported model not found; run `uv run export` first.")

    from churn_prediction.api import app

    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Churn Prediction API (Offline Demo)" in home_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    pred_resp = client.post("/predict", json=VALID_CUSTOMER)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn"], bool)

    invalid_resp = client.post(
        "/predict",
        json={**VALID_CUSTOMER, "contract": "monthly", "tenure": -5},
    )
    assert invalid_resp.status_code == 422
