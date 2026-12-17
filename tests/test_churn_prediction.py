"""Tests that run without the real dataset, MLflow, or an exported model."""

import random

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from churn_prediction import api, config
from churn_prediction.data import clean_data
from churn_prediction.predict import predict
from churn_prediction.report import build_report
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

CHOICES = {
    "gender": ["female", "male"],
    "seniorcitizen": [0, 1],
    "partner": ["yes", "no"],
    "dependents": ["yes", "no"],
    "phoneservice": ["yes", "no"],
    "multiplelines": ["yes", "no", "no_phone_service"],
    "internetservice": ["dsl", "fiber_optic", "no"],
    "onlinesecurity": ["yes", "no", "no_internet_service"],
    "onlinebackup": ["yes", "no", "no_internet_service"],
    "deviceprotection": ["yes", "no", "no_internet_service"],
    "techsupport": ["yes", "no", "no_internet_service"],
    "streamingtv": ["yes", "no", "no_internet_service"],
    "streamingmovies": ["yes", "no", "no_internet_service"],
    "contract": ["month-to-month", "one_year", "two_year"],
    "paperlessbilling": ["yes", "no"],
    "paymentmethod": [
        "electronic_check",
        "mailed_check",
        "bank_transfer_(automatic)",
        "credit_card_(automatic)",
    ],
}


def make_dataset(rows: int = 300) -> pd.DataFrame:
    """Build a small, deterministic, cleaned-looking dataset with both classes."""
    rng = random.Random(config.RANDOM_STATE)
    records = []
    for _ in range(rows):
        record = {col: rng.choice(values) for col, values in CHOICES.items()}
        record["tenure"] = rng.randint(0, 72)
        record["monthlycharges"] = round(rng.uniform(18, 118), 2)
        record["totalcharges"] = round(record["tenure"] * record["monthlycharges"], 2)
        churn_chance = 0.6 if record["contract"] == "month-to-month" else 0.1
        record[config.TARGET] = int(rng.random() < churn_chance)
        records.append(record)
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return make_dataset()


@pytest.fixture(scope="module")
def pipeline(dataset):
    df_train, _ = split_data(dataset)
    return train_model(df_train, LogisticRegression(solver="liblinear"))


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
    assert cleaned["internetservice"].tolist() == ["dsl", "fiber_optic"]
    assert cleaned["totalcharges"].tolist() == [0.0, 840.0]
    assert cleaned["churn"].tolist() == [0, 1]


def test_customer_schema_accepts_valid_and_rejects_invalid():
    assert Customer(**VALID_CUSTOMER).tenure == 1

    for bad in (
        {"contract": "monthly"},
        {"tenure": -5},
        {"monthlycharges": 0},
        {"seniorcitizen": 2},
        {"gender": "other"},
    ):
        with pytest.raises(ValidationError):
            Customer(**{**VALID_CUSTOMER, **bad})


def test_customer_schema_rejects_missing_field():
    incomplete = {k: v for k, v in VALID_CUSTOMER.items() if k != "contract"}
    with pytest.raises(ValidationError):
        Customer(**incomplete)


def test_split_is_stratified_and_reproducible(dataset):
    train_a, val_a = split_data(dataset)
    train_b, _ = split_data(dataset)
    assert train_a.index.equals(train_b.index)
    assert len(val_a) == pytest.approx(len(dataset) * config.TEST_SIZE, abs=1)
    assert train_a.churn.mean() == pytest.approx(val_a.churn.mean(), abs=0.03)


def test_three_models_train_and_evaluate(dataset):
    df_train, df_val = split_data(dataset)
    models = [
        LogisticRegression(solver="liblinear", C=1.0),
        DecisionTreeClassifier(max_depth=3, random_state=config.RANDOM_STATE),
        RandomForestClassifier(
            n_estimators=10, max_depth=3, random_state=config.RANDOM_STATE
        ),
    ]
    for model in models:
        accuracy, roc_auc = evaluate(train_model(df_train, model), df_val)
        assert 0.0 <= accuracy <= 1.0
        assert roc_auc > 0.5, f"{type(model).__name__} should beat random guessing"


def test_predict_returns_probability(pipeline):
    probability = predict(pipeline, Customer(**VALID_CUSTOMER))
    assert 0.0 <= probability <= 1.0


@pytest.fixture
def client(pipeline, monkeypatch):
    """API client whose startup loads the small test pipeline instead of model/."""
    monkeypatch.setattr(api, "load_model", lambda: pipeline)
    with TestClient(api.app) as test_client:
        yield test_client


def test_api_health_and_demo_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    home = client.get("/")
    assert home.status_code == 200
    assert "Churn Prediction API" in home.text


def test_api_predict_valid_customer(client):
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] == (body["churn_probability"] >= config.THRESHOLD)


def test_api_rejects_invalid_customer(client):
    response = client.post(
        "/predict", json={**VALID_CUSTOMER, "contract": "monthly", "tenure": -5}
    )
    assert response.status_code == 422


def test_load_model_fails_clearly_when_model_is_missing(tmp_path):
    from churn_prediction.predict import load_model

    with pytest.raises(FileNotFoundError, match="uv run export"):
        load_model(tmp_path / "missing")


def test_report_ranks_runs_by_accuracy():
    runs = pd.DataFrame(
        {
            "params.model": ["decision_tree", "logistic_regression"],
            "params.C": [None, "0.1"],
            "params.max_depth": ["6", None],
            "metrics.accuracy": [0.80, 0.82],
            "metrics.roc_auc": [0.84, 0.86],
        }
    )
    report = build_report(runs)
    assert report.index("logistic_regression") < report.index("| decision_tree")
    assert "**Champion:** `logistic_regression`" in report
