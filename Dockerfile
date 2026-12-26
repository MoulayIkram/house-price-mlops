# Stage 1: build the wheels of the pinned dependencies
FROM python:3.13-slim AS builder

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements-docker.txt

# Stage 2: runtime
FROM python:3.13-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=builder /wheels /wheels
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements-docker.txt \
    && rm -rf /wheels
COPY src/ ./src/

# Run as a non-root user. /app/logs holds the prediction journal and
# /mlflow-data the registry (used by the mlflow service of docker-compose);
# both are owned by appuser so that named volumes stay writable.
RUN useradd --create-home appuser \
    && mkdir -p /app/logs /mlflow-data \
    && chown -R appuser:appuser /app /mlflow-data

USER appuser

EXPOSE 8000

# The model comes from the registry (MLFLOW_TRACKING_URI), not from the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]