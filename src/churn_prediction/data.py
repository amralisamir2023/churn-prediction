from pathlib import Path
import pandas as pd
import structlog

from churn_prediction import config

log = structlog.get_logger()


def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """Load the raw IBM HR Employee Attrition CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Put the IBM HR Attrition CSV file in the data/ folder."
        )
    df = pd.read_csv(path)
    log.info("data_loaded", rows=len(df), columns=df.shape[1])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names, text values, and the attrition (churn) target."""
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    text_columns = list(df.select_dtypes(exclude="number").columns)
    for col in text_columns:
        df[col] = (
            df[col].str.lower().str.strip().str.replace(r"\s+", "_", regex=True)
        )

    df = df.rename(columns={config.RAW_TARGET: config.TARGET})
    df[config.TARGET] = (df[config.TARGET] == "yes").astype(int)

    log.info(
        "data_cleaned",
        rows=len(df),
        churn_rate=round(float(df[config.TARGET].mean()), 3),
    )
    return df
