import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from src import config
from src.tracking import compare, conventions
from src.tracking.run_experiments import track_model


@pytest.fixture
def mlflow_sandbox(tmp_path):
    """A throw-away MLflow database and artifact folder for one test."""
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-experiment", tmp_path / "artifacts")
    yield "test-experiment"
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


@pytest.fixture
def linear_run(mlflow_sandbox):
    run_id = track_model("linear", "tester", "unit-test", importance_repeats=1)
    return mlflow.get_run(run_id), run_id


def test_run_has_mandatory_tags(linear_run):
    run, _ = linear_run

    for tag in conventions.REQUIRED_TAGS:
        assert run.data.tags[tag]
    assert run.data.tags["author"] == "tester"
    assert run.data.tags["stage"] == "unit-test"
    assert run.data.tags["mlflow.runName"] == "linear__unit-test"


def test_run_logs_params_and_metrics(linear_run):
    run, _ = linear_run

    assert run.data.params["model_name"] == "linear"
    assert run.data.params["random_state"] == str(config.RANDOM_STATE)
    for metric in ("cv_rmse_log", "cv_rmse_log_std", "validation_rmse_log"):
        assert metric in run.data.metrics
    assert run.data.metrics["fit_seconds"] > 0


def test_run_logs_every_artifact_of_the_schema(linear_run):
    _, run_id = linear_run
    client = mlflow.MlflowClient()

    def listed(path=None):
        names = []
        for item in client.list_artifacts(run_id, path):
            names += listed(item.path) if item.is_dir else [item.path]
        return names

    names = listed()
    for expected in (
        conventions.ARTIFACT_CONFIG,
        conventions.ARTIFACT_COLUMNS,
        conventions.ARTIFACT_FINGERPRINT,
        conventions.ARTIFACT_RESIDUALS,
        conventions.ARTIFACT_IMPORTANCE,
    ):
        assert expected in names
    # MLflow 3 stores the model as a "logged model" linked to the run
    assert len(client.get_run(run_id).outputs.model_outputs) == 1


def test_no_personal_path_is_logged(linear_run):
    _, run_id = linear_run

    for path in (conventions.ARTIFACT_CONFIG, conventions.ARTIFACT_FINGERPRINT):
        local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path)
        text = open(local, encoding="utf-8").read()
        assert str(config.PROJECT_ROOT) not in text
        assert "Users" not in text


def test_logged_model_predicts_like_a_fresh_one(linear_run):
    _, run_id = linear_run
    from src.data.loader import load_data, remove_outliers
    from src.data.split import split_data
    from src.models.candidates import build_candidate

    df = remove_outliers(load_data(config.TRAIN_PATH))
    X_train, X_val, y_train, _ = split_data(df)

    logged = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    fresh = build_candidate("linear").fit(X_train, y_train)

    np.testing.assert_allclose(
        logged.predict(X_val), fresh.predict(X_val), rtol=1e-9, atol=1e-6
    )


def test_replaying_a_run_gives_the_same_metrics(mlflow_sandbox):
    first = mlflow.get_run(track_model("linear", "a", "replay", 1)).data.metrics
    second = mlflow.get_run(track_model("linear", "b", "replay", 1)).data.metrics

    assert first["validation_rmse_log"] == pytest.approx(second["validation_rmse_log"])
    assert first["cv_rmse_log"] == pytest.approx(second["cv_rmse_log"])


def test_build_tags_rejects_empty_values():
    with pytest.raises(ValueError):
        conventions.build_tags("", "stage", "abc")


def test_fingerprint_is_deterministic_and_sensitive(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x\n1\n")
    b.write_text("x\n2\n")

    assert conventions.file_sha256(a) == conventions.file_sha256(a)
    assert conventions.file_sha256(a) != conventions.file_sha256(b)
    assert len(conventions.data_version(a)) == 12


def _runs(rows):
    columns = ["model", "stage", "data_version", "cv_rmse_log", "cv_rmse_log_std"]
    frame = pd.DataFrame(rows, columns=columns + ["fit_seconds", "start_time"])
    return frame


def test_rank_runs_orders_by_cv_error():
    runs = _runs(
        [
            ("rf", "s", "v", 0.13, 0.01, 3.0, 1),
            ("ridge", "s", "v", 0.11, 0.02, 0.1, 2),
            ("linear", "s", "v", 0.12, 0.01, 0.1, 3),
        ]
    )

    ranked = compare.rank_runs(runs)

    assert list(ranked["model"]) == ["ridge", "linear", "rf"]
    assert list(ranked["rank"]) == [1, 2, 3]
    assert compare.best_run(ranked)["model"] == "ridge"


def test_rank_runs_breaks_ties_with_spread_then_duration():
    runs = _runs(
        [
            ("a", "s", "v", 0.11, 0.02, 1.0, 1),
            ("b", "s", "v", 0.11, 0.01, 5.0, 2),
            ("c", "s", "v", 0.11, 0.01, 2.0, 3),
        ]
    )

    assert list(compare.rank_runs(runs)["model"]) == ["c", "b", "a"]


def test_latest_per_model_keeps_the_most_recent_replay():
    runs = _runs(
        [
            ("ridge", "s", "v", 0.20, 0.01, 1.0, 1),
            ("ridge", "s", "v", 0.11, 0.01, 1.0, 2),
        ]
    )

    latest = compare.latest_per_model(runs)

    assert len(latest) == 1
    assert latest.iloc[0]["cv_rmse_log"] == 0.11


def test_best_run_fails_without_runs():
    with pytest.raises(ValueError):
        compare.best_run(_runs([]))


def test_load_runs_reads_tracked_runs(linear_run, mlflow_sandbox):
    runs = compare.load_runs(experiment=mlflow_sandbox)

    assert list(runs["model"]) == ["linear"]
    assert json.loads(runs.iloc[0].to_json())["author"] == "tester"


def test_save_report_writes_table_and_chart(tmp_path):
    ranked = compare.rank_runs(
        _runs(
            [
                ("ridge", "s", "v", 0.11, 0.01, 0.1, 1),
                ("linear", "s", "v", 0.12, 0.01, 0.1, 2),
            ]
        )
    )

    compare.save_report(ranked, tmp_path / "out")

    assert (tmp_path / "out" / "runs_comparison.csv").exists()
    assert (tmp_path / "out" / "runs_comparison.png").exists()


def test_load_runs_on_empty_experiment_returns_empty_table(mlflow_sandbox):
    assert compare.load_runs(experiment=mlflow_sandbox).empty
