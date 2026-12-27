import json
from dataclasses import replace

import mlflow
import pandas as pd
import pytest

from src import config
from src.pipeline import steps
from src.pipeline.__main__ import main
from src.pipeline.settings import DEFAULT_PATH, load_settings
from src.tracking import conventions

CONFIG_TEXT = """
[data]
raw_train = "{raw}"
processed_dir = "{processed}"
[model]
name = "{model}"
path = "{model_path}"
metrics_path = "{metrics_path}"
[thresholds]
max_rmse_log = {max_rmse_log}
max_mae = 16300
max_degradation = 0.0
[mlflow]
stage = "pipeline"
register = false
registered_model_name = "TestModel"
"""


def write_config(tmp_path, raw=None, model="linear", max_rmse_log=0.16):
    raw = raw or config.TRAIN_PATH
    path = tmp_path / "pipeline.toml"
    path.write_text(
        CONFIG_TEXT.format(
            raw=raw.as_posix(),
            processed=(tmp_path / "processed").as_posix(),
            model=model,
            model_path=(tmp_path / "model.joblib").as_posix(),
            metrics_path=(tmp_path / "metrics.json").as_posix(),
            max_rmse_log=max_rmse_log,
        ),
        encoding="utf-8",
    )
    return path


def broken_raw_file(tmp_path, change):
    df = pd.read_csv(config.TRAIN_PATH, **config.READ_CSV_KWARGS)
    path = tmp_path / "broken.csv"
    change(df).to_csv(path, index=False, na_rep="NA")
    return path


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """One complete run of the cheapest model, shared by several tests."""
    tmp = tmp_path_factory.mktemp("pipeline")
    settings = load_settings(write_config(tmp))
    return settings, steps.run_all(settings, track=False)


@pytest.fixture
def mlflow_sandbox(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-experiment", tmp_path / "artifacts")
    yield tmp_path
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


# --- Settings -------------------------------------------------------------------


def test_default_configuration_is_valid():
    settings = load_settings(DEFAULT_PATH)

    assert settings.model_name == "ridge"
    assert settings.raw_train.is_absolute()
    assert settings.max_rmse_log == 0.16


def test_missing_configuration_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.toml")


def test_missing_key_is_named(tmp_path):
    path = write_config(tmp_path)
    path.write_text(path.read_text().replace("max_mae = 16300", ""))

    with pytest.raises(ValueError, match="max_mae"):
        load_settings(path)


def test_unknown_model_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown model"):
        load_settings(write_config(tmp_path, model="xgboost"))


def test_non_positive_threshold_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        load_settings(write_config(tmp_path, max_rmse_log=-1))


def test_log_dict_has_no_absolute_path():
    logged = load_settings(DEFAULT_PATH).as_log_dict()

    assert logged["raw_train"] == "data/raw/train.csv"
    assert str(config.PROJECT_ROOT) not in json.dumps(logged)


# --- Steps ----------------------------------------------------------------------


def test_prepare_splits_without_losing_rows(pipeline_run):
    settings, _ = pipeline_run
    train = pd.read_csv(settings.processed_dir / steps.TRAIN_FILE)
    val = pd.read_csv(settings.processed_dir / steps.VALIDATION_FILE)

    assert len(train) + len(val) == 1458
    assert config.TARGET in train.columns
    assert config.ID_COLUMN not in train.columns


def test_pipeline_reproduces_the_reference_score(pipeline_run):
    _, report = pipeline_run

    assert report["passed"]
    assert report["metrics"]["rmse_log"] == pytest.approx(0.1282, abs=1e-3)


def test_pipeline_is_deterministic(pipeline_run):
    settings, first = pipeline_run

    second = steps.run_all(settings, track=False)

    assert second["metrics"] == first["metrics"]


def test_evaluate_uses_the_saved_model(pipeline_run):
    settings, first = pipeline_run

    assert steps.evaluate_model(settings)["metrics"] == first["metrics"]
    assert json.loads(settings.metrics_path.read_text())["passed"]


def test_thresholds_can_fail(pipeline_run):
    settings, _ = pipeline_run

    report = steps.evaluate_model(replace(settings, max_rmse_log=0.01))

    assert not report["passed"]
    assert "rmse_log" in report["failures"][0]


def test_check_thresholds_by_hand():
    metrics = {"rmse_log": 0.2, "mae": 10_000}

    assert steps.check_thresholds(metrics, 0.16, 16_300) == ["rmse_log 0.2000 > 0.16"]
    assert steps.check_thresholds(metrics, 0.3, 16_300) == []


def test_train_needs_prepared_data(tmp_path):
    settings = load_settings(write_config(tmp_path))

    with pytest.raises(FileNotFoundError, match="prepare"):
        steps.train_model(settings)


# --- Input validation -----------------------------------------------------------


def test_out_of_range_value_is_rejected(tmp_path):
    raw = broken_raw_file(tmp_path, lambda df: df.assign(OverallQual=11))
    settings = load_settings(write_config(tmp_path, raw=raw))

    with pytest.raises(ValueError, match="outside"):
        steps.prepare_data(settings)


def test_wrong_type_is_rejected(tmp_path):
    raw = broken_raw_file(tmp_path, lambda df: df.assign(LotArea="abc"))
    settings = load_settings(write_config(tmp_path, raw=raw))

    with pytest.raises(TypeError):
        steps.prepare_data(settings)


def test_missing_column_is_rejected(tmp_path):
    raw = broken_raw_file(tmp_path, lambda df: df.drop(columns=["LotArea"]))
    settings = load_settings(write_config(tmp_path, raw=raw))

    with pytest.raises(ValueError, match="Missing required columns"):
        steps.prepare_data(settings)


def test_extra_column_in_validation_data_is_rejected(pipeline_run):
    settings, _ = pipeline_run
    path = settings.processed_dir / steps.VALIDATION_FILE
    original = path.read_text(encoding="utf-8")
    try:
        df = pd.read_csv(path, **config.READ_CSV_KWARGS).assign(Surprise=1.0)
        df.to_csv(path, index=False, na_rep="NA")
        with pytest.raises(ValueError):
            steps.evaluate_model(settings)
    finally:
        path.write_text(original, encoding="utf-8")


def test_dropped_column_in_validation_data_is_rejected(pipeline_run):
    settings, _ = pipeline_run
    path = settings.processed_dir / steps.VALIDATION_FILE
    original = path.read_text(encoding="utf-8")
    try:
        df = pd.read_csv(path, **config.READ_CSV_KWARGS).drop(columns=["LotArea"])
        df.to_csv(path, index=False, na_rep="NA")
        with pytest.raises(ValueError, match="LotArea"):
            steps.evaluate_model(settings)
    finally:
        path.write_text(original, encoding="utf-8")


# --- MLflow ---------------------------------------------------------------------


def test_tracked_run_has_tags_metrics_and_clean_config(mlflow_sandbox):
    settings = load_settings(write_config(mlflow_sandbox))

    report = steps.run_all(settings, author="tester", track=True)
    run = mlflow.get_run(report["run_id"])

    assert run.data.tags["author"] == "tester"
    assert run.data.tags["stage"] == "pipeline"
    assert run.data.metrics["thresholds_passed"] == 1.0
    assert run.data.metrics["validation_rmse_log"] == pytest.approx(0.1282, abs=1e-3)
    path = mlflow.artifacts.download_artifacts(
        run_id=report["run_id"], artifact_path="config/pipeline_settings.json"
    )
    assert str(config.PROJECT_ROOT) not in open(path, encoding="utf-8").read()
    assert report["registered_version"] is None


def test_register_creates_a_model_version_linked_to_the_run(mlflow_sandbox):
    settings = replace(load_settings(write_config(mlflow_sandbox)), register=True)

    report = steps.run_all(settings, author="tester", track=True)
    version = mlflow.MlflowClient().get_model_version(
        "TestModel", report["registered_version"]
    )

    assert version.run_id == report["run_id"]


# --- Command line ---------------------------------------------------------------


def test_cli_steps_and_exit_codes(tmp_path):
    path = str(write_config(tmp_path))

    assert main(["--config", path, "prepare"]) == 0
    assert main(["--config", path, "train"]) == 0
    assert main(["--config", path, "evaluate"]) == 0
    assert main(["--config", path, "all", "--author", "tester", "--no-track"]) == 0


def test_cli_returns_one_when_thresholds_fail(tmp_path):
    path = str(write_config(tmp_path, max_rmse_log=0.01))

    assert main(["--config", path, "all", "--author", "tester", "--no-track"]) == 1


def test_tracked_run_stores_the_drift_reference(mlflow_sandbox):
    settings = load_settings(write_config(mlflow_sandbox))

    report = steps.run_all(settings, author="tester", track=True)
    path = mlflow.artifacts.download_artifacts(
        run_id=report["run_id"], artifact_path="reference/reference.csv"
    )
    stored = pd.read_csv(path, keep_default_na=False)

    assert list(stored.columns) == [
        "GrLivArea",
        "YearBuilt",
        "OverallQual",
        "Neighborhood",
    ]
    assert len(stored) == 1166
