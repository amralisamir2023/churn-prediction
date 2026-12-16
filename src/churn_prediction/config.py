from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = PROJECT_ROOT / "model"

TARGET = "churn"
NUMERICAL = ["tenure", "monthlycharges", "totalcharges"]
CATEGORICAL = [
    "gender",
    "seniorcitizen",
    "partner",
    "dependents",
    "phoneservice",
    "multiplelines",
    "internetservice",
    "onlinesecurity",
    "onlinebackup",
    "deviceprotection",
    "techsupport",
    "streamingtv",
    "streamingmovies",
    "contract",
    "paperlessbilling",
    "paymentmethod",
]

TEST_SIZE = 0.2
RANDOM_STATE = 42
THRESHOLD = 0.5

# Hyperparameter search spaces for the 3 model families
C_VALUES = [1.0, 0.1, 0.01]
MAX_DEPTHS = [3, 6, None]
RF_MAX_DEPTHS = [5, 8, None]
RF_N_ESTIMATORS = 100

# MLflow tracking & registry settings
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "churn-prediction"
MODEL_NAME = "churn-model"
MODEL_ALIAS = "champion"
