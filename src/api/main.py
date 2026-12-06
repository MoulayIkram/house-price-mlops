import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.api.logging_utils import LOGGER_NAME, configure_logging
from src.api.model_store import ModelUnavailable, describe, load_champion
from src.api.prediction_log import PredictionLog
from src.api.schemas import HouseInput
from src.api.settings import get_settings

configure_logging(get_settings().log_level)
log = logging.getLogger(LOGGER_NAME)


@asynccontextmanager
async def lifespan(app):
    """Load the model at startup so that the first request is not slow.

    A failure does not stop the API: the model is loaded again on the next
    request, which lets the API start before the registry is ready.
    """
    try:
        get_model()
    except Exception as exc:
        log.error("model not loaded at startup", extra={"error": type(exc).__name__})
    yield


app = FastAPI(
    lifespan=lifespan,
    title="House Prices Prediction API",
    version="1.0.0",
    description=(
        "Estimates the sale price of a house (Ames, Iowa, 2006-2010). "
        "Errors: 422 invalid input, 404 unknown prediction, 503 model unavailable, "
        "500 unexpected error. Every response carries an `X-Request-ID` header."
    ),
)


class ActualPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actual_price: float = Field(ge=config.TARGET_RANGE[0], le=config.TARGET_RANGE[1])


@lru_cache(maxsize=1)
def get_model():
    """The production model and its version, loaded once from the registry."""
    return load_champion(get_settings())


def get_prediction_log():
    return PredictionLog(get_settings().log_dir)


def _unavailable_detail(exc):
    if isinstance(exc, ModelUnavailable):
        return str(exc)
    return "Prediction model is unavailable."


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        log.exception("unhandled error", extra={"request_id": request_id})
        response = JSONResponse(
            status_code=500, content={"detail": "Internal server error."}
        )
        response.headers["X-Error-Type"] = type(exc).__name__
    response.headers["X-Request-ID"] = request_id
    log.info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round((time.perf_counter() - start) * 1000, 2),
        },
    )
    return response


@app.get("/health", summary="Is the API able to serve predictions?")
def health():
    try:
        _, version = get_model()
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "detail": _unavailable_detail(exc)},
        )
    return {"status": "ok", "model_version": version}


@app.get("/model-info", summary="Which model is served?")
def model_info():
    try:
        model, version = get_model()
    except Exception as exc:
        raise HTTPException(503, detail=_unavailable_detail(exc)) from exc
    info = describe(get_settings(), version)
    info["n_input_features"] = len(model.feature_names_in_)
    return info


@app.post("/predict", summary="Estimate the price of a house")
def predict(house: HouseInput, request: Request):
    request_id = request.state.request_id
    try:
        model, model_version = get_model()
    except Exception as exc:
        log.error("model unavailable", extra={"request_id": request_id})
        raise HTTPException(503, detail=_unavailable_detail(exc)) from exc

    try:
        features = house.to_dataframe()
        # Match the exact feature order used during model training
        features = features.reindex(columns=model.feature_names_in_)
        prediction = float(model.predict(features)[0])
    except (ValueError, TypeError, KeyError) as exc:
        log.warning(
            "values not processable",
            extra={"request_id": request_id, "error": type(exc).__name__},
        )
        raise HTTPException(
            422, detail="The model cannot process these values."
        ) from exc
    except Exception as exc:
        log.exception("prediction failed", extra={"request_id": request_id})
        raise HTTPException(500, detail="Prediction failed.") from exc

    prediction_id = uuid.uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat()
    price = round(prediction, 2)
    try:
        get_prediction_log().record_prediction(
            prediction_id, house.model_dump(), price, model_version, timestamp
        )
    except OSError:
        log.error("prediction journal not written", extra={"request_id": request_id})

    return {
        "prediction_id": prediction_id,
        "estimated_price": price,
        "currency": "USD",
        "model_version": model_version,
        "timestamp": timestamp,
    }


@app.post(
    "/predictions/{prediction_id}/actual",
    status_code=201,
    summary="Attach the real sale price to a past prediction",
)
def attach_actual_price(prediction_id: str, body: ActualPrice):
    journal = get_prediction_log()
    if not journal.has_prediction(prediction_id):
        raise HTTPException(404, detail="Unknown prediction_id.")
    journal.record_actual(prediction_id, body.actual_price)
    return {"prediction_id": prediction_id, "actual_price": body.actual_price}
