import os
import subprocess
import sys

import mlflow
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression

import src.api.main as api
from src import config
from src.api.model_store import ModelUnavailable
from src.deploy import smoke_test
from src.registry import lifecycle
from src.registry.__main__ import main as registry_main
from src.tracking import conventions
from tests.test_api_ops import FakeModel, running_server, serve, unavailable
from tests.test_pipeline import write_config

NAME = "TestModel"


def run_python(code, **env):
    """Run a small script in a fresh interpreter (clean import state)."""
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": str(config.PROJECT_ROOT), **env},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return done.stdout.strip()


# --- Smoke test -----------------------------------------------------------------


def test_every_check_passes_on_a_healthy_api(monkeypatch):
    serve(monkeypatch)

    with running_server(api.app) as url:
        results = smoke_test.run_checks(url)

    assert [name for name, passed, _ in results if not passed] == []
    assert len(results) == 5


def test_checks_fail_when_the_model_is_unavailable(monkeypatch):
    unavailable(monkeypatch, ModelUnavailable("No model"))

    with running_server(api.app) as url:
        results = dict((name, passed) for name, passed, _ in smoke_test.run_checks(url))

    assert not results["health is ok"]
    assert not results["prediction is plausible"]
    assert not results["real price can be attached (201)"]


def test_implausible_price_fails_the_check(monkeypatch):
    class Absurd(FakeModel):
        def predict(self, X):
            return [5.0]

    serve(monkeypatch, Absurd())

    with running_server(api.app) as url:
        results = dict((name, passed) for name, passed, _ in smoke_test.run_checks(url))

    assert not results["prediction is plausible"]


def test_wait_until_healthy(monkeypatch):
    serve(monkeypatch)
    with running_server(api.app) as url:
        assert smoke_test.wait_until_healthy(url, timeout=5, interval=0.1)

    unavailable(monkeypatch, ModelUnavailable("down"))
    with running_server(api.app) as url:
        assert not smoke_test.wait_until_healthy(url, timeout=1, interval=0.2)


def test_wait_until_healthy_when_nothing_listens():
    assert not smoke_test.wait_until_healthy(
        "http://127.0.0.1:9", timeout=1, interval=0.2
    )


def test_cli_exit_codes(monkeypatch, capsys):
    serve(monkeypatch)
    with running_server(api.app) as url:
        assert smoke_test.main(["--url", url, "--timeout", "5"]) == 0
    assert "SMOKE TEST PASSED" in capsys.readouterr().out

    assert smoke_test.main(["--url", "http://127.0.0.1:9", "--timeout", "1"]) == 1
    assert "not healthy" in capsys.readouterr().out


# --- First champion -------------------------------------------------------------


@pytest.fixture
def registry(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-deploy", tmp_path / "artifacts")
    yield uri, MlflowClient()
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def register():
    with mlflow.start_run():
        mlflow.log_metrics({"validation_rmse_log": 0.12, "validation_mae": 14000})
        model = LinearRegression().fit([[0], [1]], [0, 1])
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME)
    return str(info.registered_model_version)


def test_bootstrap_makes_the_first_champion(registry):
    _, client = registry
    version = register()

    lifecycle.bootstrap_champion(client, NAME, version)

    assert str(client.get_model_version_by_alias(NAME, "champion").version) == version
    assert lifecycle.get_status(client, NAME, version) == lifecycle.PRODUCTION


def test_bootstrap_is_refused_once_a_champion_exists(registry):
    _, client = registry
    first = register()
    lifecycle.bootstrap_champion(client, NAME, first)
    second = register()

    with pytest.raises(ValueError, match="validate and promote"):
        lifecycle.bootstrap_champion(client, NAME, second)

    assert lifecycle.get_status(client, NAME, second) == lifecycle.CANDIDATE


def test_bootstrap_command(registry, tmp_path):
    uri, client = registry
    version = register()
    base = ["--config", str(write_config(tmp_path)), "--tracking-uri", uri]

    assert registry_main([*base, "bootstrap", "--version", version]) == 0
    with pytest.raises(ValueError):
        registry_main([*base, "bootstrap", "--version", version])


# --- Configuration through the environment --------------------------------------


def test_tracking_uri_comes_from_the_environment():
    code = "from src import config; print(config.MLFLOW_TRACKING_URI)"

    assert run_python(code, MLFLOW_TRACKING_URI="http://mlflow:5000") == (
        "http://mlflow:5000"
    )


def test_tracking_uri_defaults_to_the_local_database():
    code = "from src import config; print(config.MLFLOW_TRACKING_URI)"
    env = {key: value for key, value in os.environ.items()}
    env.pop("MLFLOW_TRACKING_URI", None)

    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.PROJECT_ROOT,
        env={**env, "PYTHONPATH": str(config.PROJECT_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.stdout.strip().startswith("sqlite:///")
    assert done.stdout.strip().endswith("mlflow.db")


def test_a_tracking_server_chooses_where_artifacts_go(monkeypatch):
    created = {}
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_registry_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda name: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: name)
    monkeypatch.setattr(
        mlflow,
        "create_experiment",
        lambda name, **kwargs: created.update(name=name, **kwargs),
    )

    conventions.configure_mlflow("http://mlflow:5000", "House")

    assert created == {"name": "House"}  # no local artifact_location


def test_the_api_does_not_import_the_training_code():
    code = (
        "import sys, src.api.main; "
        "print('src.registry' in sys.modules, 'src.pipeline' in sys.modules)"
    )

    assert run_python(code) == "False False"
