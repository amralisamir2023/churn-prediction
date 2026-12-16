from pathlib import Path
import pandas as pd
import structlog

from churn_prediction import config

log = structlog.get_logger()


def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Put the Telco CSV file in the data/ folder."
        )
    df = pd.read_csv(path)
    log.info("data_loaded", rows=len(df), columns=df.shape[1])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names, string values, totalcharges, and churn target."""
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    text_columns = list(df.select_dtypes(exclude="number").columns)
    for col in text_columns:
        df[col] = df[col].str.lower().str.replace(" ", "_")

    df.totalcharges = pd.to_numeric(
        df.totalcharges,
        errors="coerce",
    ).fillna(0)

    df.churn = (df.churn == "yes").astype(int)

    log.info(
        "data_cleaned",
        rows=len(df),
        churn_rate=round(float(df.churn.mean()), 3),
    )
    return df
