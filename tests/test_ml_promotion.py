from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)

from ml import promotion


def run(score, checksum="same", configuration="v2-random_forest", status="FINISHED"):
    return SimpleNamespace(
        info=SimpleNamespace(status=status),
        data=SimpleNamespace(
            metrics={"validation_roc_auc": score, "test_roc_auc": 0.99},
            tags={"validation_sha256": checksum, "configuration": configuration},
        ),
    )


def version(number, run_id):
    return SimpleNamespace(version=number, run_id=run_id, status="READY")


@pytest.fixture
def registry(monkeypatch):
    client = Mock()
    candidate, champion = version("2", "candidate"), version("1", "incumbent")
    versions = {"candidate": candidate, "incumbent": champion}
    client.get_model_version_by_alias.return_value = champion
    client.get_run.side_effect = {"candidate": run(0.71), "incumbent": run(0.70)}.__getitem__
    client.get_model_version.return_value = candidate
    client.search_model_versions.return_value = [champion]

    def set_alias(name, alias, number):
        client.get_model_version_by_alias.side_effect = None
        client.get_model_version_by_alias.return_value = next(v for v in versions.values() if v.version == number)

    client.set_registered_model_alias.side_effect = set_alias
    load = Mock()
    register = Mock(return_value=candidate)
    monkeypatch.setattr(promotion.mlflow.pyfunc, "load_model", load)
    monkeypatch.setattr(promotion.mlflow, "register_model", register)
    return client, load, register


def test_promotes_at_exact_improvement_threshold(registry):
    client, load, register = registry
    result = promotion.promote(client, "candidate")
    assert result["decision"] == "promoted" and result["champion_version"] == "2"
    load.assert_called_once_with("runs:/candidate/model")
    register.assert_called_once_with("runs:/candidate/model", promotion.MODEL_NAME)
    client.set_registered_model_alias.assert_called_once_with(promotion.MODEL_NAME, "champion", "2")
    assert promotion.get_champion(client).run_id == "candidate"


@pytest.mark.parametrize(
    ("score", "checksum", "reason"),
    [
        (0.64, "same", "below 0.65"),
        (0.709, "same", "improvement is below 0.01"),
        (0.80, "other", "checksums differ"),
    ],
)
def test_rejection_retains_the_incumbent(registry, score, checksum, reason):
    client, load, register = registry
    client.get_run.side_effect = {"candidate": run(score, checksum), "incumbent": run(0.70)}.__getitem__
    result = promotion.promote(client, "candidate")
    assert result["decision"] == "rejected" and reason in result["reason"]
    assert result["champion_version"] == "1"
    assert promotion.get_champion(client).run_id == "incumbent"
    client.set_registered_model_alias.assert_not_called()
    load.assert_not_called()
    register.assert_not_called()


@pytest.mark.parametrize(("configuration", "score", "decision"), [
    ("v2-logistic", 0.65, "promoted"),
    ("v2-logistic", 0.64, "rejected"),
    ("v2-random_forest", 0.80, "rejected"),
])
def test_bootstrap_requires_approved_baseline_and_quality_floor(registry, configuration, score, decision):
    client, _, register = registry
    client.get_run.side_effect = None
    client.get_run.return_value = run(score, configuration=configuration)
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Missing alias", error_code=RESOURCE_DOES_NOT_EXIST,
    )
    result = promotion.promote(client, "candidate", bootstrap=True)
    assert result["decision"] == decision
    assert register.called == (decision == "promoted")


def test_existing_champion_is_retained_on_rerun(registry):
    client, _, register = registry
    result = promotion.promote(client, "incumbent")
    assert result["decision"] == "retained" and result["champion_version"] == "1"
    client.set_registered_model_alias.assert_not_called()
    register.assert_not_called()


def test_missing_model_when_alias_lookup_reports_invalid_parameter(registry):
    client, _, _ = registry
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Missing alias", error_code=INVALID_PARAMETER_VALUE,
    )
    client.get_registered_model.side_effect = MlflowException(
        "Missing model", error_code=RESOURCE_DOES_NOT_EXIST,
    )
    assert promotion.get_champion(client) is None


def test_unloadable_artifact_leaves_champion_intact(registry):
    client, load, register = registry
    load.side_effect = OSError("Artifact unavailable")
    with pytest.raises(OSError, match="Artifact unavailable"):
        promotion.promote(client, "candidate")
    assert promotion.get_champion(client).run_id == "incumbent"
    client.set_registered_model_alias.assert_not_called()
    register.assert_not_called()


def test_missing_validation_evidence_cannot_change_alias(registry):
    client, _, _ = registry
    client.get_run.side_effect = None
    client.get_run.return_value = run(float("nan"))
    with pytest.raises(ValueError, match="valid validation ROC-AUC"):
        promotion.promote(client, "candidate")
    client.set_registered_model_alias.assert_not_called()
