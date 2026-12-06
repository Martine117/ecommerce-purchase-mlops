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
    monkeypatch.delenv("MODEL_NAME", raising=False)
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

@pytest.mark.parametrize(
    ("model_name", "champion_version"),
    [
        (None, "1"),                          # default production model
        ("ecommerce-purchase-demo", "2"),     # demo model from MODEL_NAME
        ("ecommerce-purchase-demo", "7"),     # newer non-champion versions exist
    ],
)
def test_loads_champion_even_when_newer_versions_exist(monkeypatch, model_name, champion_version):
    if model_name:
        monkeypatch.setenv("MODEL_NAME", model_name)
    else:
        monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.setenv("GIT_SHA", "abc123")
    expected_name = model_name or "ecommerce-purchase-predictor"

    model = Mock()
    model.predict.return_value = np.array([True])
    model.predict_proba.return_value = np.array([[0.2, 0.8]])
    registry = Mock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version=champion_version)
    # a newer candidate exists in the registry but does not hold the champion alias
    registry.search_model_versions.return_value = [
        SimpleNamespace(version=str(int(champion_version) + 1)),
        SimpleNamespace(version=champion_version),
    ]
    loader = Mock(return_value=model)
    monkeypatch.setattr(main, "configure_tracking", Mock())
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", loader)

    with TestClient(main.app) as client:
        info = client.get("/model-info").json()

    assert info == {"model_name": expected_name, "model_version": champion_version, "git_sha": "abc123"}
    loader.assert_called_once_with(f"models:/{expected_name}/{champion_version}")


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("missing_alias", LookupError),
        ("registry_unreachable", ConnectionError),
        ("warmup_fails", ValueError),
    ],
)
def test_app_does_not_start_when_champion_cannot_serve(monkeypatch, failure, expected_error):
    monkeypatch.delenv("MODEL_NAME", raising=False)
    registry = Mock()
    model = Mock()
    if failure == "missing_alias":
        registry.get_model_version_by_alias.side_effect = LookupError("alias champion not found")
    elif failure == "registry_unreachable":
        registry.get_model_version_by_alias.side_effect = ConnectionError("registry unreachable")
    else:
        registry.get_model_version_by_alias.return_value = SimpleNamespace(version="1")
        model.predict_proba.side_effect = ValueError("model cannot predict")
    monkeypatch.setattr(main, "configure_tracking", Mock())
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", Mock(return_value=model))

    with pytest.raises(expected_error), TestClient(main.app):
        pass