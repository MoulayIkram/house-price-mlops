
import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.api.main as api
from src.api.main import get_model
from src.api.schemas import HouseInput

client = TestClient(api.app)

VALID_PAYLOAD = {
    "OverallQual": 7,
    "GrLivArea": 1710,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr",
}


class FakeModel:
    def __init__(self):
        self.feature_names_in_ = np.array(
            list(HouseInput(**VALID_PAYLOAD).to_dataframe().columns)
        )

    def predict(self, X):
        return np.array([206115.54])


@pytest.fixture
def mock_model(monkeypatch):
    monkeypatch.setattr(
        api, "get_model", lambda: (FakeModel(), "1")
    )


def test_valid_prediction(mock_model):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()
    assert data["estimated_price"] == 206115.54
    assert data["currency"] == "USD"
    assert data["model_version"] == "1"
    assert "timestamp" in data


def test_missing_required_field():
    payload = VALID_PAYLOAD.copy()
    del payload["OverallQual"]

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_wrong_type():
    payload = VALID_PAYLOAD.copy()
    payload["OverallQual"] = "abc"

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_out_of_range_value():
    payload = VALID_PAYLOAD.copy()
    payload["OverallQual"] = 11

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_model_unavailable(monkeypatch):
    def failing_model():
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(api, "get_model", failing_model)

    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503


def test_prediction_consistency():
    model, version = get_model()

    payload = HouseInput(**VALID_PAYLOAD)
    features = payload.to_dataframe()
    features = features.reindex(columns=model.feature_names_in_)

    expected = float(model.predict(features)[0])

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["estimated_price"] == round(expected, 2)
    assert response.json()["model_version"] == str(version)
