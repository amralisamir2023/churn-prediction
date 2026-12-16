# Churn Prediction Project

End-to-end Telco Customer Churn prediction pipeline covering Sections 1–5:
- **Data Preparation & Cleaning**: `pandas` cleaning, type coercion, and reproducible train/validation split.
- **Experiment Tracking (3+ Models)**: `MLflow` tracking across `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier`.
- **Model Registry**: Automated selection and registration of the best model with the `@champion` alias.
- **Model Export**: Standalone model export to `model/` for container portability.
- **Input Validation & Serving**: `Pydantic` schemas (`Customer`, `Prediction`), `structlog` structured logging, and `FastAPI` REST API.
- **Containerization**: Production `Dockerfile` and `.dockerignore` using `uv` and `fastapi run`.

## Workflow Commands

```bash
# 1. Sync environment
uv sync

# 2. Train all 3 model families (9 runs) and log to MLflow
uv run train

# 3. (Optional) Inspect experiments in MLflow UI
uv run mlflow ui

# 4. Register the best model as @champion
uv run register

# 5. Export the @champion model to model/
uv run export

# 6. Run a sample CLI prediction
uv run predict

# 7. Run the FastAPI server locally
uv run fastapi dev src/churn_prediction/api.py

# 8. Run tests
uv run pytest
```

## Docker Packaging

```bash
# Build the image (after running `uv run export`)
docker build -t churn-api .

# Run the container
docker run -d --name churn -p 8000:8000 churn-api

# Check logs & test
docker logs churn
```

API docs are available at `http://localhost:8000/docs`.
