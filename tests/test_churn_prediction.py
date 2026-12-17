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
from churn_prediction.schemas import Employee
from churn_prediction.train import evaluate, split_data, train_model

VALID_EMPLOYEE = {
    "businesstravel": "travel_frequently",
    "department": "sales",
    "educationfield": "marketing",
    "gender": "male",
    "jobrole": "sales_representative",
    "maritalstatus": "single",
    "overtime": "yes",
    "age": 29,
    "distancefromhome": 10,
    "joblevel": 1,
    "monthlyincome": 2400,
    "numcompaniesworked": 3,
    "stockoptionlevel": 0,
    "totalworkingyears": 5,
    "yearsatcompany": 1,
    "yearssincelastpromotion": 0,
    "environmentsatisfaction": 2,
    "jobsatisfaction": 2,
    "worklifebalance": 2,
}

CHOICES = {
    "businesstravel": ["non-travel", "travel_rarely", "travel_frequently"],
    "department": ["sales", "research_development", "human_resources"],
    "educationfield": [
        "life_sciences",
        "medical",
        "marketing",
        "technical_degree",
        "human_resources",
        "other",
    ],
    "gender": ["female", "male"],
    "jobrole": ["sales_executive", "research_scientist", "manager"],
    "maritalstatus": ["single", "married", "divorced"],
    "overtime": ["yes", "no"],
}


def make_dataset(rows: int = 300) -> pd.DataFrame:
    """Build a small, deterministic, cleaned-looking dataset with both classes."""
    rng = random.Random(config.RANDOM_STATE)
    records = []
    for _ in range(rows):
        record = {col: rng.choice(values) for col, values in CHOICES.items()}
        record["age"] = rng.randint(18, 60)
        record["distancefromhome"] = rng.randint(1, 29)
        record["joblevel"] = rng.randint(1, 5)
        record["monthlyincome"] = rng.randint(1000, 20000)
        record["numcompaniesworked"] = rng.randint(0, 9)
        record["stockoptionlevel"] = rng.randint(0, 3)
        record["totalworkingyears"] = rng.randint(0, 40)
        record["yearsatcompany"] = rng.randint(0, 20)
        record["yearssincelastpromotion"] = rng.randint(0, 15)
        record["environmentsatisfaction"] = rng.randint(1, 4)
        record["jobsatisfaction"] = rng.randint(1, 4)
        record["worklifebalance"] = rng.randint(1, 4)
        churn_chance = 0.5 if record["overtime"] == "yes" else 0.1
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


def test_clean_data_normalizes_and_encodes_target():
    raw = pd.DataFrame(
        {
            "Age": [41, 33],
            "Attrition": ["Yes", "No"],
            "BusinessTravel": ["Travel_Rarely", "Non-Travel"],
            "Department": ["Research  Development", "Sales"],
            "JobRole": ["Sales Executive", "Research Scientist"],
            "OverTime": ["Yes", "No"],
            "MonthlyIncome": [5993, 5130],
        }
    )
    cleaned = clean_data(raw)
    assert "monthlyincome" in cleaned.columns
    assert "attrition" not in cleaned.columns
    assert cleaned["department"].tolist() == ["research_development", "sales"]
    assert cleaned["jobrole"].tolist() == ["sales_executive", "research_scientist"]
    assert cleaned["businesstravel"].tolist() == ["travel_rarely", "non-travel"]
    assert cleaned["churn"].tolist() == [1, 0]


def test_employee_schema_accepts_valid_and_rejects_invalid():
    assert Employee(**VALID_EMPLOYEE).age == 29

    for bad in (
        {"businesstravel": "sometimes"},
        {"age": -5},
        {"monthlyincome": 0},
        {"jobsatisfaction": 5},
        {"gender": "other"},
    ):
        with pytest.raises(ValidationError):
            Employee(**{**VALID_EMPLOYEE, **bad})


def test_employee_schema_rejects_missing_field():
    incomplete = {k: v for k, v in VALID_EMPLOYEE.items() if k != "overtime"}
    with pytest.raises(ValidationError):
        Employee(**incomplete)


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
    probability = predict(pipeline, Employee(**VALID_EMPLOYEE))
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


def test_api_predict_valid_employee(client):
    response = client.post("/predict", json=VALID_EMPLOYEE)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] == (body["churn_probability"] >= config.THRESHOLD)


def test_api_rejects_invalid_employee(client):
    response = client.post(
        "/predict", json={**VALID_EMPLOYEE, "businesstravel": "sometimes", "age": -5}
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
