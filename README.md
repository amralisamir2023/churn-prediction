# Churn Prediction

Predict whether an employee will leave the company (churn / attrition), from the IBM HR Employee Attrition dataset
(1,470 employees, about 16% left).
The project follows the course sections 1 to 5: data preparation, three models tracked with MLflow,
a registered champion model, a FastAPI service, and a Docker image.

```
data  ->  train (3 models, MLflow)  ->  register (@champion)  ->  export (model/)  ->  API  ->  Docker
```

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 for you)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (on Windows it needs WSL 2). Keep it open while you use Docker.
- The dataset file `data/IBM-HR-Attrition.csv` (already included, see [data/README.md](data/README.md))

## Quick start

```bash
uv sync                  # install the exact libraries from uv.lock
uv run pytest            # tests (no dataset needed)

uv run train             # train 3 model families (9 runs) and log them to MLflow
uv run mlflow ui         # optional: compare runs at http://127.0.0.1:5000
uv run register          # register the best run as churn-model@champion
uv run export            # copy the champion into model/ (this is what Docker ships)
uv run report            # write reports/model_comparison.md
uv run predict           # one sample prediction in the terminal
uv run fastapi dev src/churn_prediction/api.py   # API on http://127.0.0.1:8000
```

On Windows you can run everything (tests, training, export, report, Docker build and run) with one command:

```powershell
.\scripts\run_pipeline.ps1            # add -SkipDocker to stop before Docker
```

## Docker

`model/` must exist before building, so run `uv run train`, `uv run register` and `uv run export` first.

```bash
docker build -t churn-api .
docker run -d --rm --name churn -p 8000:8000 churn-api
docker ps                # STATUS shows "healthy" after a few seconds
docker logs churn
docker stop churn
```

Then open:

| URL | What it is |
| --- | --- |
| http://localhost:8000/ | demo page: edit an employee and press Predict (works offline) |
| http://localhost:8000/docs | interactive API docs (Swagger, needs internet for its assets) |
| http://localhost:8000/health | health check |

Or from the terminal:

```bash
uv run python demo_client.py     # health check, one valid and one invalid request
```

## API

`POST /predict` takes the 19 employee fields and returns the churn probability and the decision:

```json
{"churn_probability": 0.9389, "churn": true}
```

Invalid values (for example `"businesstravel": "sometimes"` or `"age": -5`) are rejected with HTTP 422.
The allowed values for each field are in `src/churn_prediction/schemas.py`.

## Models and results

Three model families are trained with a few settings each (9 runs in MLflow, experiment `churn-prediction`):

| Model | Settings tried |
| --- | --- |
| Logistic Regression | `C` = 1.0, 0.1, 0.01 |
| Decision Tree | `max_depth` = 3, 6, None |
| Random Forest | 100 trees, `max_depth` = 5, 8, None |

The champion is the run with the best validation accuracy: Logistic Regression with `C` = 1.0
(accuracy 0.8776, ROC AUC 0.7909). Only about 16% of the employees left, so a model that always answers "stays" already scores
about 0.84 accuracy; the ROC AUC is the fairer comparison (Random Forest with `max_depth` = 8 has the best one, 0.8164). After `uv run report`, the full comparison table is in
[reports/model_comparison.md](reports/model_comparison.md). The split is 80/20, stratified, with `random_state=42`.

## Project layout

```
src/churn_prediction/
  config.py     paths, feature lists, hyperparameters, MLflow names
  data.py       load and clean the CSV
  train.py      train 3 model families, log runs to MLflow
  register.py   pick the best run, register it, set the @champion alias
  export.py     copy the champion into model/
  report.py     write the model comparison table
  schemas.py    Employee / Prediction (Pydantic validation)
  predict.py    load the model and predict
  api.py        FastAPI app (/predict, /health, demo page)
  templates/    demo page
tests/          unit and API tests (no dataset or model needed)
scripts/        run_pipeline.ps1
Dockerfile      image with the API and the exported model
```

## Team

Each member owns one part and answers questions about it.

| Part | Files | Owner |
| --- | --- | --- |
| Data: loading and cleaning | `data.py`, `test_clean_data` | Amr Ali |
| Settings and project definition | `config.py`, `pyproject.toml`, `uv.lock`, `README.md` | Hazem |
| Training: split, pipeline, evaluation, the 3 models, MLflow run logging | `train.py` (whole file), tests for split and models | Mahmoud Abdelhamid |
| Registry and comparison report | `register.py`, `report.py`, report test | Ofa |
| Export and automation | `export.py`, `.github/workflows/ci.yml`, `scripts/run_pipeline.ps1`, `demo_client.py`, `run_*.bat` | Omar Tarek |
| Validation and prediction | `schemas.py`, `predict.py`, schema and predict tests | Mohamed Ayman |
| API server | `api.py`, `logger.py`, `templates/demo.html`, API tests | Maher |
| Docker | `Dockerfile`, `.dockerignore` | Louay Essam |

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `Dataset not found at ...` | Put the CSV in `data/` (see `data/README.md`). |
| `Model not found at ... Run uv run export first.` | Run `uv run train`, `uv run register`, then `uv run export`. |
| `COPY model/ model/` fails in `docker build` | `model/` is missing: run `uv run export` first. |
| `docker` cannot connect to the engine | Open Docker Desktop and wait until the engine is running. |
| Port 8000 is busy | Use `-p 9000:8000` and open `localhost:9000`. |
| Container starts but the browser cannot reach it | The server must listen on `0.0.0.0`: the image uses `fastapi run`, not `fastapi dev`. |
| `/docs` looks empty without internet | Use the demo page at `/` instead. |
