import json
import logging
import socket
import sys
import threading
import time
from contextlib import contextmanager

import mlflow
import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression

import src.api.main as api
from src.api import model_store
from src.api.benchmark import SAMPLE_HOUSE, run_benchmark
from src.api.logging_utils import LOGGER_NAME, JsonFormatter
from src.api.model_store import ModelUnavailable, describe, load_champion
from src.api.prediction_log import PredictionLog
from src.api.schemas import HouseInput
from src.api.settings import get_settings
from src.tracking import conventions

client = TestClient(api.app)
PAYLOAD = {
    "OverallQual": 7,
    "GrLivArea": 1710,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr",
}


class FakeModel:
    def __init__(self, error=None):
        self.error = error
        self.feature_names_in_ = np.array(
            list(HouseInput(**PAYLOAD).to_dataframe().columns)
        )

    def predict(self, X):
        if self.error:
            raise self.error
        return np.array([206115.54])


def serve(monkeypatch, model=None, version="1"):
    monkeypatch.setattr(api, "get_model", lambda: (model or FakeModel(), version))


def unavailable(monkeypatch, error):
    def failing():
        raise error

    monkeypatch.setattr(api, "get_model", failing)


def journal():
    return PredictionLog(get_settings().log_dir)


@contextmanager
def running_server(app):
    """The API on a real local port, in a thread; stopped cleanly at the end."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


# --- Health and model information -----------------------------------------------


def test_health_ok(monkeypatch):
    serve(monkeypatch, version="3")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "3"}


def test_health_gives_the_explicit_reason(monkeypatch):
    unavailable(monkeypatch, ModelUnavailable("No model 'X' with alias 'champion'."))

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"
    assert "alias 'champion'" in response.json()["detail"]


def test_health_hides_unexpected_error_details(monkeypatch):
    unavailable(monkeypatch, RuntimeError("password=secret"))

    response = client.get("/health")

    assert response.status_code == 503
    assert "secret" not in response.text


def test_model_info(monkeypatch):
    serve(monkeypatch, version="2")
    monkeypatch.setattr(api, "describe", lambda settings, version: {"version": version})

    data = client.get("/model-info").json()

    assert data["version"] == "2"
    assert data["n_input_features"] == 79


def test_model_info_unavailable(monkeypatch):
    unavailable(monkeypatch, ModelUnavailable("down"))

    assert client.get("/model-info").status_code == 503


# --- Errors, request id and logs ------------------------------------------------


def test_request_id_is_generated_and_echoed(monkeypatch):
    serve(monkeypatch)

    assert len(client.get("/health").headers["X-Request-ID"]) == 32
    echoed = client.get("/health", headers={"X-Request-ID": "abc-1"})
    assert echoed.headers["X-Request-ID"] == "abc-1"


def test_unprocessable_values_give_422_without_echo(monkeypatch):
    serve(monkeypatch, FakeModel(ValueError("unknown level 'CollgCr'")))

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 422
    assert "CollgCr" not in response.text
    assert journal().read(journal().predictions_path) == []


def test_unexpected_error_gives_500_without_details(monkeypatch):
    serve(monkeypatch, FakeModel(RuntimeError("internal secret")))

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}


def test_model_unavailable_gives_503_with_reason(monkeypatch):
    unavailable(monkeypatch, ModelUnavailable("The model registry is not reachable."))

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 503
    assert response.json()["detail"] == "The model registry is not reachable."


def test_request_log_is_json_and_has_no_content(monkeypatch, caplog):
    serve(monkeypatch)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        client.post("/predict", json=PAYLOAD, headers={"X-Request-ID": "r-42"})

    line = JsonFormatter().format(caplog.records[-1])
    record = json.loads(line)
    assert record["request_id"] == "r-42"
    assert (record["method"], record["path"], record["status"]) == (
        "POST",
        "/predict",
        200,
    )
    assert "duration_ms" in record
    assert "CollgCr" not in line and "1710" not in line


def test_json_formatter_keeps_the_exception_name_only():
    try:
        raise KeyError("secret value")
    except KeyError:
        record = logging.LogRecord(
            "x", logging.ERROR, __file__, 1, "boom", None, sys.exc_info()
        )

    payload = json.loads(JsonFormatter().format(record))

    assert payload["exception"] == "KeyError"
    assert "secret" not in json.dumps(payload)


# --- Prediction journal and real prices -----------------------------------------


def test_prediction_is_journaled(monkeypatch):
    serve(monkeypatch, version="5")

    data = client.post("/predict", json=PAYLOAD).json()
    records = journal().read(journal().predictions_path)

    assert len(records) == 1
    assert records[0]["prediction_id"] == data["prediction_id"]
    assert records[0]["model_version"] == "5"
    assert records[0]["estimated_price"] == 206115.54
    assert records[0]["inputs"]["Neighborhood"] == "CollgCr"
    assert "actual_price" not in records[0]


def test_journal_failure_does_not_block_the_prediction(monkeypatch):
    serve(monkeypatch)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(PredictionLog, "record_prediction", broken)

    assert client.post("/predict", json=PAYLOAD).status_code == 200


def test_real_price_is_attached_to_a_prediction(monkeypatch):
    serve(monkeypatch)
    prediction_id = client.post("/predict", json=PAYLOAD).json()["prediction_id"]

    response = client.post(
        f"/predictions/{prediction_id}/actual", json={"actual_price": 215000}
    )

    assert response.status_code == 201
    actuals = journal().read(journal().actuals_path)
    assert actuals[0]["prediction_id"] == prediction_id
    assert actuals[0]["actual_price"] == 215000


def test_real_price_for_unknown_prediction_is_404():
    response = client.post("/predictions/nope/actual", json={"actual_price": 1000})

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body", [{"actual_price": 0}, {"actual_price": -5}, {"actual_price": "abc"}, {}]
)
def test_invalid_real_price_is_422(monkeypatch, body):
    serve(monkeypatch)
    prediction_id = client.post("/predict", json=PAYLOAD).json()["prediction_id"]

    assert (
        client.post(f"/predictions/{prediction_id}/actual", json=body).status_code
        == 422
    )


def test_journal_reads_nothing_when_files_do_not_exist(tmp_path):
    empty = PredictionLog(tmp_path / "none")

    assert empty.read(empty.predictions_path) == []
    assert not empty.has_prediction("x")


# --- Settings -------------------------------------------------------------------


def test_default_settings():
    settings = get_settings({})

    assert settings.model_name == "HousePricesRegression"
    assert settings.model_alias == "champion"
    assert settings.log_level == "INFO"
    assert settings.tracking_uri.startswith("sqlite:///")


def test_settings_come_from_the_environment():
    env = {
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MODEL_NAME": "Other",
        "MODEL_ALIAS": "staging",
        "LOG_LEVEL": "debug",
        "LOG_DIR": "/data/logs",
    }

    settings = get_settings(env)

    assert settings.tracking_uri == "http://mlflow:5000"
    assert (settings.model_name, settings.model_alias) == ("Other", "staging")
    assert settings.log_level == "DEBUG"


def test_invalid_log_level_is_rejected():
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        get_settings({"LOG_LEVEL": "LOUD"})


# --- Loading the model from the registry ----------------------------------------


@pytest.fixture
def registry(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-api", tmp_path / "artifacts")
    yield uri
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def settings_for(uri):
    return get_settings({"MLFLOW_TRACKING_URI": uri, "MODEL_NAME": "ApiTestModel"})


def test_unknown_alias_gives_an_explicit_message(registry):
    with pytest.raises(ModelUnavailable, match="alias 'champion'"):
        load_champion(settings_for(registry))


def test_champion_is_loaded_and_described(registry):
    with mlflow.start_run():
        mlflow.log_metrics({"validation_rmse_log": 0.12, "validation_mae": 14000})
        model = LinearRegression().fit([[0], [1]], [0, 1])
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name="ApiTestModel"
        )
    MlflowClient().set_registered_model_alias(
        "ApiTestModel", "champion", info.registered_model_version
    )
    settings = settings_for(registry)

    loaded, version = load_champion(settings)
    details = describe(settings, version)

    assert version == str(info.registered_model_version)
    assert loaded.predict([[1]])[0] == pytest.approx(1.0)
    assert details["validation_metrics"]["rmse_log"] == 0.12
    assert details["status"] == "candidate"


def test_unreachable_registry_gives_an_explicit_message(monkeypatch, registry):
    class Broken:
        def get_model_version_by_alias(self, name, alias):
            raise ConnectionError("no route")

    monkeypatch.setattr(model_store, "MlflowClient", Broken)

    with pytest.raises(ModelUnavailable, match="not reachable"):
        load_champion(settings_for(registry))


def test_unloadable_model_gives_an_explicit_message(monkeypatch, registry):
    class Found:
        def get_model_version_by_alias(self, name, alias):
            return type("Version", (), {"version": 7})()

    def cannot_load(uri):
        raise OSError("artifact missing")

    monkeypatch.setattr(model_store, "MlflowClient", Found)
    monkeypatch.setattr(model_store.mlflow.sklearn, "load_model", cannot_load)

    with pytest.raises(ModelUnavailable, match="Version 7"):
        load_champion(settings_for(registry))


def test_describe_never_raises(registry):
    details = describe(settings_for(registry), "99")

    assert details["version"] == "99"
    assert "run_id" not in details


# --- Latency measurement --------------------------------------------------------


def test_benchmark_against_a_running_server(monkeypatch):
    serve(monkeypatch)

    with running_server(api.app) as url:
        report = run_benchmark(url, SAMPLE_HOUSE, requests=20, workers=2)

    assert report["errors"] == 0
    assert report["requests"] == 20
    assert 0 < report["p50_ms"] <= report["p95_ms"] <= report["p99_ms"]
    assert report["throughput_rps"] > 0


def test_benchmark_fails_when_the_api_is_down():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    with pytest.raises(RuntimeError, match="Every request failed"):
        run_benchmark(f"http://127.0.0.1:{port}", requests=3, workers=1)


# --- Startup --------------------------------------------------------------------


def test_model_is_loaded_at_startup(monkeypatch):
    calls = []

    def loader():
        calls.append("loaded")
        return FakeModel(), "1"

    monkeypatch.setattr(api, "get_model", loader)

    with TestClient(api.app) as started:
        assert started.get("/health").status_code == 200

    assert calls[0] == "loaded"


def test_api_starts_even_if_the_registry_is_not_ready(monkeypatch):
    unavailable(monkeypatch, ModelUnavailable("not ready"))

    with TestClient(api.app) as started:
        assert started.get("/health").status_code == 503
        serve(monkeypatch)  # the registry becomes ready later
        assert started.get("/health").status_code == 200
