from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main


SAMPLE = {
    "Month": "May",
    "OperatingSystems": 3,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 1,
    "VisitorType": "Returning_Visitor",
    "Weekend": True,
}


@pytest.fixture
def api(monkeypatch):
    model = Mock()
    model.predict.return_value = np.array([False])
    model.predict_proba.return_value = np.array([[0.75, 0.25]])

    registry = Mock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version="1")
    loader = Mock(return_value=model)

    monkeypatch.setattr(main, "configure_tracking", Mock())
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", loader)

    with TestClient(main.app) as client:
        yield client, model, registry, loader


@pytest.mark.parametrize(
    ("purchase", "probability"),
    [(False, 0.0), (False, 0.25), (True, 1.0)],
)
def test_predict_returns_result_and_model_version(api, purchase, probability):
    client, model, _, _ = api
    model.predict.return_value = np.array([purchase])
    model.predict_proba.return_value = np.array([[1 - probability, probability]])

    response = client.post("/predict", json=SAMPLE)

    assert response.status_code == 200
    assert response.json() == {
        "purchase": purchase,
        "probability": probability,
        "model_version": "1",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {**SAMPLE, "Browser": 9},
        {**SAMPLE, "Browser": "2"},
        {key: value for key, value in SAMPLE.items() if key != "Weekend"},
    ],
)
def test_predict_rejects_invalid_input(api, payload):
    client, model, _, _ = api
    model.predict.reset_mock()
    model.predict_proba.reset_mock()

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    model.predict.assert_not_called()
    model.predict_proba.assert_not_called()


def test_ready_and_predict_report_the_version_loaded_at_startup(api):
    client, _, registry, loader = api

    # Simulate champion moving to version 2 after the app has started.
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version="2")

    ready = client.get("/ready")
    prediction = client.post("/predict", json=SAMPLE)

    assert ready.status_code == 200
    assert ready.json() == {"ready": True, "model_version": "1"}
    assert prediction.status_code == 200
    assert prediction.json()["model_version"] == "1"
    loader.assert_called_once_with("models:/ecommerce-purchase-predictor/1")
    registry.get_model_version_by_alias.assert_called_once_with(
        "ecommerce-purchase-predictor", "champion"
    )