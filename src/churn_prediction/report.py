"""Write a model comparison table (from MLflow) to reports/model_comparison.md."""

from datetime import date

import mlflow
import structlog

from churn_prediction import config
from churn_prediction.logger import configure_logging

log = structlog.get_logger()

REPORT_PATH = config.PROJECT_ROOT / "reports" / "model_comparison.md"


def _fmt(value) -> str:
    """Show missing values (None / NaN) as '-'."""
    if value is None or value != value:
        return "-"
    return str(value)


def build_report(runs) -> str:
    """Build a Markdown table with one row per run, best accuracy first."""
    runs = runs.sort_values("metrics.accuracy", ascending=False)
    lines = [
        "# Model comparison",
        "",
        f"Generated on {date.today().isoformat()} from the MLflow experiment "
        f"`{config.EXPERIMENT_NAME}` ({len(runs)} runs). Best accuracy first.",
        "",
        "| Rank | Model | C | max_depth | Accuracy | ROC AUC |",
        "| ---: | --- | --- | --- | ---: | ---: |",
    ]
    for rank, (_, row) in enumerate(runs.iterrows(), start=1):
        lines.append(
            f"| {rank} | {row['params.model']} | {_fmt(row.get('params.C'))} "
            f"| {_fmt(row.get('params.max_depth'))} "
            f"| {row['metrics.accuracy']:.4f} | {row['metrics.roc_auc']:.4f} |"
        )
    best = runs.iloc[0]
    lines += [
        "",
        f"**Champion:** `{best['params.model']}` with accuracy "
        f"{best['metrics.accuracy']:.4f} and ROC AUC {best['metrics.roc_auc']:.4f}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Read all runs of the experiment and save the comparison table."""
    configure_logging()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])
    if runs.empty:
        raise RuntimeError("No runs found. Run `uv run train` first.")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(runs), encoding="utf-8")
    log.info("report_written", path=str(REPORT_PATH), runs=len(runs))


if __name__ == "__main__":
    main()
