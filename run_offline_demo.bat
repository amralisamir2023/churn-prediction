@echo off
cd /d "%~dp0"
echo Starting Churn Prediction API in OFFLINE mode...
echo API will be available at: http://127.0.0.1:8000
echo Swagger UI (needs internet for CDN): http://127.0.0.1:8000/docs
echo Offline Demo Client: run "uv run --offline python demo_client.py" in another terminal.
echo.
uv run --offline fastapi run src/churn_prediction/api.py --host 127.0.0.1 --port 8000
pause
