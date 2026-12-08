from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main
from ml.drift import compare_distributions

SAMPLE = {
    "Month": "May", "OperatingSystems": 3, "Browser": 2, "Region": 1,
    "TrafficType": 1, "VisitorType": "Returning_Visitor", "Weekend": True,
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MODEL_NAME", raising=False)
    model = Mock()
    model.predict.return_value = np.array([True])
    model.predict_proba.return_value = np.array([[0.3, 0.7]])
    registry = Mock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version="4")
    monkeypatch.setattr(main, "configure_tracking", Mock())
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", Mock(return_value=model))
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.mark.parametrize("given", ["abc123", None])
def test_request_id_is_returned(client, given):
    headers = {"X-Request-ID": given} if given else {}
    response = client.post("/predict", json=SAMPLE, headers=headers)
    assert response.status_code == 200
    returned = response.headers["X-Request-ID"]
    assert returned == given if given else len(returned) == 12


def test_metrics_lists_all_five_metrics(client):
    client.post("/predict", json=SAMPLE)
    text = client.get("/metrics").text
    for name in ("http_requests_total", "http_request_duration_seconds",
                 "predictions_total", "model_info", "feature_drift"):
        assert name in text
    assert 'predictions_total{model_version="4",prediction="1"}' in text
    assert 'model_info{model_version="4"} 1.0' in text


@pytest.mark.parametrize(("enabled", "expected"), [("true", 500), (None, 200)])
def test_fault_injection_only_when_enabled(client, monkeypatch, enabled, expected):
    if enabled:
        monkeypatch.setenv("ENABLE_FAULT_INJECTION", enabled)
    else:
        monkeypatch.delenv("ENABLE_FAULT_INJECTION", raising=False)
    response = client.post("/predict", json=SAMPLE, headers={"X-Fail": "1"})
    assert response.status_code == expected


@pytest.mark.parametrize(
    ("live", "reference", "expected"),
    [
        (["a", "b"], {"a": 0.5, "b": 0.5}, 0.0),   # identical
        (["a", "a"], {"b": 1.0}, 1.0),             # no overlap
        (["a", "a", "a", "b"], {"a": 0.5, "b": 0.5}, 0.25),
    ],
)
def test_compare_distributions(live, reference, expected):
    assert compare_distributions(pd.Series(live), reference) == pytest.approx(expected)
