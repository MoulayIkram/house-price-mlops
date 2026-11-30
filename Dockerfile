# Stage 1: Build dependencies
FROM python:3.13-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime
FROM python:3.13-slim AS runtime

WORKDIR /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
COPY requirements.txt .
COPY mlflow.db .
RUN python -c "import sqlite3; c=sqlite3.connect('/app/mlflow.db'); c.execute(\"UPDATE experiments SET artifact_location = REPLACE(artifact_location, 'file:c:/Users/ikram moulay/OneDrive/Desktop/S5-GL/MLOps/Projet_MLOps/house-price-mlops/notebooks/mlruns', 'file:/app/notebooks/mlruns')\"); c.execute(\"UPDATE model_versions SET storage_location = REPLACE(storage_location, 'file:c:/Users/ikram moulay/OneDrive/Desktop/S5-GL/MLOps/Projet_MLOps/house-price-mlops/notebooks/mlruns', 'file:/app/notebooks/mlruns')\"); c.commit(); c.close()"
COPY notebooks/mlruns/ ./notebooks/mlruns/

# Run as a non-root user
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
