@echo off
cd /d "%~dp0"
echo Starting MLflow UI in OFFLINE mode...
echo Open http://127.0.0.1:5000 in your browser.
echo.
uv run --offline mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
pause
