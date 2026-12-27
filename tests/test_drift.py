import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression

from src import config
from src.api.prediction_log import PredictionLog
from src.api.settings import get_settings
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.monitoring import (
    drift,
    drift_reference,
    drift_replay,
    drift_report,
    drift_simulate,
)
from src.tracking import conventions

COLUMNS = config.DRIFT_NUMERIC_FEATURES + config.DRIFT_CATEGORICAL_FEATURES


@pytest.fixture(scope="module")
def data():
    """Reference = training houses, pool = validation houses (never seen)."""
    df = remove_outliers(load_data(config.TRAIN_PATH))
    X_train, X_val, _, _ = split_data(df)
    return X_train, X_val[COLUMNS].reset_index(drop=True)


def window(pool, n=200, seed=42):
    return pool.sample(n=n, random_state=seed).reset_index(drop=True)


# --- Measures, checked by hand ---------------------------------------------------


def test_psi_by_hand():
    # (0.8 - 0.5) ln(0.8 / 0.5) + (0.2 - 0.5) ln(0.2 / 0.5) = 0.4159
    assert drift.psi_from_proportions([0.5, 0.5], [0.8, 0.2]) == pytest.approx(
        0.4159, abs=1e-4
    )
    assert drift.psi_from_proportions([0.3, 0.7], [0.3, 0.7]) == pytest.approx(0.0)


def test_psi_of_a_numeric_variable():
    values = np.arange(100)

    assert drift.psi_numeric(values, values) == pytest.approx(0.0)
    assert drift.psi_numeric(values, values + 50) > config.DRIFT_PSI_ALERT


def test_status_from_psi_thresholds():
    assert drift.status_from_psi(0.05) == drift.OK
    assert drift.status_from_psi(0.10) == drift.WARNING
    assert drift.status_from_psi(0.24) == drift.WARNING
    assert drift.status_from_psi(0.25) == drift.ALERT


def test_status_from_p_value_thresholds():
    assert drift.status_from_p_value(0.5) == drift.OK
    assert drift.status_from_p_value(0.005) == drift.WARNING
    assert drift.status_from_p_value(0.0005) == drift.ALERT


def test_worst_status():
    assert drift.worst([drift.OK, drift.WARNING, drift.OK]) == drift.WARNING
    assert drift.worst([drift.WARNING, drift.ALERT]) == drift.ALERT
    assert drift.worst([]) == drift.OK


def test_ks_detects_a_shift_and_accepts_the_same_data():
    values = np.arange(200)

    assert drift.ks_numeric(values, values)[1] == pytest.approx(1.0)
    assert drift.ks_numeric(values, values + 100)[1] < 0.001


def test_chi_square_same_and_different_proportions():
    reference = ["a"] * 50 + ["b"] * 50

    assert drift.chi_square_categorical(reference, ["a"] * 48 + ["b"] * 52)[1] > 0.05
    assert drift.chi_square_categorical(reference, ["a"] * 90 + ["b"] * 10)[1] < 0.001


def test_chi_square_detects_a_new_level():
    reference = ["a"] * 50 + ["b"] * 50

    _, p_value = drift.chi_square_categorical(
        reference, ["a"] * 40 + ["b"] * 40 + ["c"] * 20
    )

    assert p_value < 0.001


def test_chi_square_with_no_testable_level_gives_no_verdict():
    # 100 different levels, 10 recent rows: no level has an expected count of 5
    reference = [f"level{i}" for i in range(100)]

    assert drift.chi_square_categorical(reference, reference[:10]) == (0.0, 1.0)


def test_chi_square_with_a_single_level_does_not_crash():
    _, p_value = drift.chi_square_categorical(["a"] * 10, ["a"] * 10)

    assert p_value > 0.05


# --- Report ----------------------------------------------------------------------


def test_unchanged_data_gives_no_alert(data):
    reference, pool = data

    report = drift.drift_report(
        drift_reference.build_reference(reference), window(pool)
    )

    assert report["status"] == drift.OK
    assert [f["feature"] for f in report["features"]] == COLUMNS
    assert report["n_reference"] == len(reference)


def test_a_unit_error_is_an_alert_on_the_right_variable(data):
    reference, pool = data
    drifted = drift_simulate.SCENARIOS["unit_error"](
        window(pool).copy(), np.random.default_rng(0)
    )

    report = drift.drift_report(drift_reference.build_reference(reference), drifted)
    status = {f["feature"]: f["status"] for f in report["features"]}

    assert report["status"] == drift.ALERT
    assert status["GrLivArea"] == drift.ALERT
    assert status["Neighborhood"] == drift.OK


def test_too_few_predictions_give_no_verdict(data):
    reference, pool = data

    report = drift.drift_report(
        drift_reference.build_reference(reference), window(pool, n=50)
    )

    assert report["status"] == drift.INSUFFICIENT
    assert report["features"] == []


def test_missing_column_is_rejected(data):
    reference, pool = data

    with pytest.raises(ValueError, match="no column"):
        drift.drift_report(
            drift_reference.build_reference(reference), pool.drop(columns=["YearBuilt"])
        )


# --- Simulation ------------------------------------------------------------------


def test_simulation_unchanged_data_rarely_alerts(data):
    reference, pool = data
    everything = pd.concat([reference[COLUMNS], pool], ignore_index=True)

    rates = drift_simulate.simulate(everything, "unchanged", 200, repeats=100)

    assert rates["alert_rate"] <= 0.03


@pytest.mark.parametrize(
    "scenario", [s for s in drift_simulate.SCENARIOS if s != "unchanged"]
)
def test_simulation_every_drift_is_detected(data, scenario):
    reference, pool = data
    everything = pd.concat([reference[COLUMNS], pool], ignore_index=True)

    rates = drift_simulate.simulate(everything, scenario, 200, repeats=40)

    assert rates["alert_rate"] >= 0.95


def test_calibration_table_has_every_scenario_and_window(data):
    reference, pool = data
    everything = pd.concat([reference[COLUMNS], pool], ignore_index=True)

    table = drift_simulate.calibration_table(everything, repeats=5)

    assert len(table) == len(drift_simulate.SCENARIOS) * len(
        drift_simulate.WINDOW_SIZES
    )


# --- Reference stored with the model ----------------------------------------------


@pytest.fixture
def mlflow_sandbox(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-drift", tmp_path / "artifacts")
    yield uri
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def test_reference_keeps_only_the_monitored_columns(data):
    reference, _ = data

    built = drift_reference.build_reference(reference)

    assert list(built.columns) == COLUMNS
    assert len(built) == len(reference)


def test_reference_needs_every_monitored_column(data):
    reference, _ = data

    with pytest.raises(ValueError, match="missing columns"):
        drift_reference.build_reference(reference.drop(columns=["Neighborhood"]))


def test_reference_is_stored_in_the_run_and_read_back(mlflow_sandbox, data):
    reference, _ = data
    with mlflow.start_run() as run:
        drift_reference.log_reference(reference)

    loaded = drift_reference.load_reference(run.info.run_id)

    pd.testing.assert_frame_equal(loaded, drift_reference.build_reference(reference))


def test_a_run_without_reference_gives_an_explicit_error(mlflow_sandbox):
    with mlflow.start_run() as run:
        pass

    with pytest.raises(
        drift_reference.ReferenceUnavailable, match="No drift reference"
    ):
        drift_reference.load_reference(run.info.run_id)


def test_reference_of_the_champion(mlflow_sandbox, data):
    reference, _ = data
    with mlflow.start_run():
        drift_reference.log_reference(reference)
        model = LinearRegression().fit([[0], [1]], [0, 1])
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name="DriftTestModel"
        )
    MlflowClient().set_registered_model_alias(
        "DriftTestModel", "champion", info.registered_model_version
    )
    settings = get_settings(
        {"MLFLOW_TRACKING_URI": mlflow_sandbox, "MODEL_NAME": "DriftTestModel"}
    )

    loaded, version = drift_reference.load_reference_from_registry(settings)

    assert version == str(info.registered_model_version)
    assert len(loaded) == len(reference)


def test_no_champion_gives_an_explicit_error(mlflow_sandbox):
    settings = get_settings(
        {"MLFLOW_TRACKING_URI": mlflow_sandbox, "MODEL_NAME": "Nobody"}
    )

    with pytest.raises(drift_reference.ReferenceUnavailable, match="alias 'champion'"):
        drift_reference.load_reference_from_registry(settings)


# --- Report from the prediction journal -------------------------------------------


def write_journal(log_dir, frame):
    journal = PredictionLog(log_dir)
    for index, row in enumerate(frame.to_dict(orient="records")):
        inputs = {
            key: (value if isinstance(value, str) else int(value))
            for key, value in row.items()
        }
        journal.record_prediction(
            f"id{index}",
            inputs,
            200000.0,
            "1",
            f"2026-12-25T10:{index // 60:02d}:{index % 60:02d}+00:00",
        )


@pytest.fixture
def reference_file(tmp_path, data):
    reference, _ = data
    path = tmp_path / "reference.csv"
    reference.to_csv(path, index=False)
    return str(path)


def test_read_journal_filters(tmp_path, data):
    _, pool = data
    write_journal(tmp_path, pool.head(120))

    everything = drift_report.read_journal(tmp_path)
    last = drift_report.read_journal(tmp_path, last=30)
    since = drift_report.read_journal(tmp_path, since="2026-12-25T10:01:00")

    assert len(everything) == 120
    assert len(last) == 30
    assert last["timestamp"].min() > everything["timestamp"].iloc[-31]
    assert len(since) == 60
    assert drift_report.read_journal(tmp_path / "nothing").empty


def test_report_command_unchanged_then_drifted(tmp_path, data, reference_file, capsys):
    _, pool = data
    unchanged, drifted = tmp_path / "unchanged", tmp_path / "drifted"
    write_journal(unchanged, window(pool))
    write_journal(
        drifted,
        drift_simulate.SCENARIOS["unit_error"](
            window(pool).copy(), np.random.default_rng(0)
        ),
    )

    code_ok = drift_report.main(
        [
            "--log-dir",
            str(unchanged),
            "--reference-file",
            reference_file,
            "--save",
            str(tmp_path / "r.json"),
        ]
    )
    text_ok = capsys.readouterr().out
    code_alert = drift_report.main(
        ["--log-dir", str(drifted), "--reference-file", reference_file]
    )
    text_alert = capsys.readouterr().out

    assert code_ok == 0 and "Overall status: OK" in text_ok
    assert code_alert == 1 and "Overall status: ALERT" in text_alert
    assert "GrLivArea" in text_alert and "PSI" in text_alert
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "ok"


def test_report_command_with_an_empty_journal(tmp_path, reference_file, capsys):
    code = drift_report.main(
        ["--log-dir", str(tmp_path / "empty"), "--reference-file", reference_file]
    )

    assert code == 0
    assert "Not enough data" in capsys.readouterr().out


def test_report_command_without_reference(tmp_path, capsys):
    code = drift_report.main(
        ["--log-dir", str(tmp_path), "--reference-file", str(tmp_path / "missing.csv")]
    )

    assert code == 2
    assert "No reference" in capsys.readouterr().out


# --- Traffic for the demonstration ---------------------------------------------


def test_payloads_are_valid_requests():
    payloads = drift_replay.build_payloads(30, "unchanged", seed=1)

    assert len(payloads) == 30
    assert set(payloads[0]) == set(COLUMNS)
    assert json.dumps(payloads)  # plain Python types only


def test_unit_error_scenario_shrinks_the_living_area():
    normal = drift_replay.build_payloads(50, "unchanged", seed=1)
    wrong = drift_replay.build_payloads(50, "unit_error", seed=1)

    assert np.mean([p["GrLivArea"] for p in wrong]) < 0.2 * np.mean(
        [p["GrLivArea"] for p in normal]
    )


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="Unknown scenario"):
        drift_replay.build_payloads(5, "nothing")


def _server(status):
    class Handler(BaseHTTPRequestHandler):
        received = []

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            Handler.received.append(json.loads(self.rfile.read(length)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, Handler


def test_replay_sends_every_request():
    server, handler = _server(200)
    try:
        result = drift_replay.replay(f"http://127.0.0.1:{server.server_port}", 12)
    finally:
        server.shutdown()

    assert result == {"sent": 12, "accepted": 12, "failed": 0}
    assert len(handler.received) == 12


def test_replay_counts_failures():
    server, _ = _server(503)
    try:
        result = drift_replay.replay(f"http://127.0.0.1:{server.server_port}", 5)
    finally:
        server.shutdown()

    assert result == {"sent": 5, "accepted": 0, "failed": 5}
