import shutil
import mlflow
import structlog

from churn_prediction import config
from churn_prediction.logger import configure_logging

log = structlog.get_logger()


def main() -> None:
    """Download the @champion model artifacts into the standalone model/ folder."""
    configure_logging()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    model_uri = f"models:/{config.MODEL_NAME}@{config.MODEL_ALIAS}"

    shutil.rmtree(config.MODEL_DIR, ignore_errors=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(config.MODEL_DIR),
    )
    log.info("model_exported", uri=model_uri, path=str(config.MODEL_DIR))


if __name__ == "__main__":
    main()
