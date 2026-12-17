from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from churn_prediction import config
from churn_prediction.logger import configure_logging
from churn_prediction.predict import load_model, predict
from churn_prediction.schemas import Customer, Prediction

DEMO_PAGE = Path(__file__).parent / "templates" / "demo.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the exported champion model once, when the server starts."""
    configure_logging()
    app.state.model = load_model()
    yield


app = FastAPI(title="Churn prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_page() -> str:
    """Small demo page that works without internet (no CDN assets)."""
    return DEMO_PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint (also used by the Docker HEALTHCHECK)."""
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(customer: Customer) -> Prediction:
    """Validate the customer payload and return churn probability and decision."""
    probability = predict(app.state.model, customer)
    return Prediction(
        churn_probability=round(probability, 4),
        churn=probability >= config.THRESHOLD,
    )
