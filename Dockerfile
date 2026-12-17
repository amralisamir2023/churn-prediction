FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project

COPY README.md ./
COPY src/ src/
RUN uv sync --locked

COPY model/ model/

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

# The slim image has no curl, so the check uses Python from the virtual environment.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["fastapi", "run", "src/churn_prediction/api.py"]
