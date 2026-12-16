from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from churn_prediction import config
from churn_prediction.logger import configure_logging
from churn_prediction.predict import load_model, predict
from churn_prediction.schemas import Customer, Prediction

configure_logging()
model = load_model()

app = FastAPI(title="Churn prediction API")

OFFLINE_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Churn Prediction API - Offline Demo</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; background: #141414; color: #f3f3f3; }
    h1 { color: #ff6b4a; }
    .card { background: #1f1f1f; border: 1px solid #333; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; }
    textarea { width: 100%; height: 220px; background: #111; color: #e6edf3; border: 1px solid #444; border-radius: 6px; padding: 0.75rem; font-family: monospace; font-size: 13px; box-sizing: border-box; }
    button { background: #ff6b4a; color: #fff; border: none; border-radius: 6px; padding: 0.6rem 1rem; cursor: pointer; font-weight: 600; margin-right: 0.5rem; margin-top: 0.5rem; }
    button.secondary { background: #2d6a4f; }
    button.warn { background: #9b2226; }
    pre { background: #111; border: 1px solid #333; border-radius: 6px; padding: 0.75rem; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>Churn Prediction API (Offline Demo)</h1>
  <div class="card">
    <p>Edit the customer JSON below or use the quick presets to test <code>POST /predict</code> and <code>GET /health</code> completely offline.</p>
    <textarea id="payload">{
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
  "totalcharges": 24.8
}</textarea>
    <div>
      <button onclick="sendPredict()">Predict Churn (POST /predict)</button>
      <button class="secondary" onclick="checkHealth()">Check Health (GET /health)</button>
      <button class="warn" onclick="loadInvalid()">Load Invalid Input (Test 422)</button>
    </div>
  </div>
  <div class="card">
    <strong>Response:</strong>
    <pre id="output">Click a button above to test the API...</pre>
  </div>
  <script>
    async function checkHealth() {
      const res = await fetch('/health');
      const data = await res.json();
      document.getElementById('output').textContent = `HTTP ${res.status}\n` + JSON.stringify(data, null, 2);
    }
    async function sendPredict() {
      const body = document.getElementById('payload').value;
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body
      });
      const data = await res.json();
      document.getElementById('output').textContent = `HTTP ${res.status}\n` + JSON.stringify(data, null, 2);
    }
    function loadInvalid() {
      const obj = JSON.parse(document.getElementById('payload').value);
      obj.contract = 'monthly';
      obj.tenure = -5;
      document.getElementById('payload').value = JSON.stringify(obj, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def offline_ui() -> str:
    """Self-contained offline demo UI with zero external CDN dependencies."""
    return OFFLINE_DEMO_HTML


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(customer: Customer) -> Prediction:
    """Validate customer payload and return churn probability and decision."""
    probability = predict(model, customer)
    return Prediction(
        churn_probability=round(probability, 4),
        churn=probability >= config.THRESHOLD,
    )
