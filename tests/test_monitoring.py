import json

import numpy as np
import pandas as pd
import pytest

import src.monitoring.simulate as simulation
from src.monitoring.performance import (
    calculate_metrics,
    load_matched_records,
    monitor_performance,
)


@pytest.fixture
def log_dir(tmp_path):
    predictions = [
        {
            "prediction_id": "p1",
            "estimated_price": 100000,
            "model_version": "1",
            "timestamp": "2026-01-01T10:00:00",
        },
        {
            "prediction_id": "p2",
            "estimated_price": 200000,
            "model_version": "1",
            "timestamp": "2026-01-01T10:01:00",
        },
    ]

    actuals = [
        {"prediction_id": "p1", "actual_price": 110000},
        {"prediction_id": "p2", "actual_price": 190000},
    ]

    (tmp_path / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in predictions),
        encoding="utf-8",
    )
    (tmp_path / "actuals.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in actuals),
        encoding="utf-8",
    )

    return tmp_path


def test_load_matched_records(log_dir):
    records = load_matched_records(log_dir)

    assert len(records) == 2
    assert records[0]["prediction_id"] == "p1"
    assert records[0]["actual_price"] == 110000


def test_calculate_metrics(log_dir):
    records = load_matched_records(log_dir)
    metrics = calculate_metrics(records)

    assert metrics["count"] == 2
    assert metrics["mae"] == 10000
    assert metrics["rmse"] == pytest.approx(10000)
    assert metrics["r2"] is not None


def test_monitor_performance_healthy(log_dir):
    result = monitor_performance(
        log_dir,
        reference_rmse=20000,
        degradation_threshold=0.10,
    )

    assert result["status"] == "healthy"
    assert result["alert"] is False


def test_monitor_performance_alert(log_dir):
    result = monitor_performance(
        log_dir,
        reference_rmse=5000,
        degradation_threshold=0.10,
    )

    assert result["status"] == "alert"
    assert result["alert"] is True


def test_monitor_performance_insufficient_data(tmp_path):
    result = monitor_performance(tmp_path)

    assert result["status"] == "insufficient_data"
    assert result["count"] == 0
    assert result["alert"] is False


def test_monitor_uses_latest_window(log_dir):
    result = monitor_performance(
        log_dir,
        window_size=1,
        reference_rmse=20000,
    )

    assert result["count"] == 1


def test_invalid_window_size(tmp_path):
    with pytest.raises(ValueError):
        monitor_performance(tmp_path, window_size=0)


def test_invalid_reference_rmse(tmp_path):
    with pytest.raises(ValueError):
        monitor_performance(tmp_path, reference_rmse=0)


def test_simulate_validation_dataset(tmp_path, monkeypatch):
    X_val = pd.DataFrame({"feature": [1, 2, 3]})
    y_val = pd.Series([100000, 200000, 300000])

    class FakeModel:
        feature_names_in_ = ["feature"]

        def predict(self, X):
            return np.array([101000, 199000, 301000])

    monkeypatch.setattr(simulation, "load_data", lambda path: "data")
    monkeypatch.setattr(simulation, "remove_outliers", lambda df: df)
    monkeypatch.setattr(
        simulation,
        "split_data",
        lambda df: (None, X_val, None, y_val),
    )
    monkeypatch.setattr(
        simulation,
        "load_champion_model",
        lambda: (FakeModel(), "1"),
    )

    monkeypatch.setattr(
        simulation.config,
        "PROJECT_ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        simulation,
        "monitor_performance",
        lambda log_dir, window_size=None: {
            "status": "healthy",
            "metrics": {"rmse": 1000},
            "alert": False,
        },
    )

    result = simulation.simulate()

    assert result["status"] == "healthy"

    log_dir = tmp_path / "logs" / "monitoring_simulation"

    assert (log_dir / "predictions.jsonl").exists()
    assert (log_dir / "actuals.jsonl").exists()
