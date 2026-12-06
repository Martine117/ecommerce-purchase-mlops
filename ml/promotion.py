"""Decide whether a verified MLflow run may replace the champion."""

import math
from decimal import Decimal

import mlflow
from mlflow.exceptions import MlflowException

MODEL_NAME = "ecommerce-purchase-predictor"
CHAMPION_ALIAS = "champion"
BASELINE = "v2-logistic"
QUALITY_FLOOR = Decimal("0.65")
MIN_IMPROVEMENT = Decimal("0.01")
VALIDATION_METRIC = "validation_roc_auc"


def get_champion(client):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        # Some backends return an invalid parameter for an alias that does not exist.
        if error.error_code == "INVALID_PARAMETER_VALUE":
            try:
                model = client.get_registered_model(MODEL_NAME)
            except MlflowException as model_error:
                if model_error.error_code == "RESOURCE_DOES_NOT_EXIST":
                    return None
                raise
            if CHAMPION_ALIAS not in model.aliases:
                return None
        raise


def validation_evidence(run):
    score = run.data.metrics.get(VALIDATION_METRIC)
    split = run.data.tags.get("validation_sha256")
    if run.info.status != "FINISHED" or score is None or not math.isfinite(score) or not 0 <= score <= 1 or not split:
        raise ValueError("Promotion requires a finished run, a valid validation ROC-AUC and a validation checksum.")
    return Decimal(str(score)), split


def promote(client, run_id, *, bootstrap=False):
    candidate = client.get_run(run_id)
    score, validation_sha = validation_evidence(candidate)
    champion = get_champion(client)
    previous_version = champion.version if champion else None

    def record(decision, reason, version=previous_version):
        client.set_tag(run_id, "promotion_decision", decision)
        client.set_tag(run_id, "promotion_reason", reason)
        if version is not None:
            client.set_tag(run_id, "promotion_champion_version", str(version))
        return {"decision": decision, "reason": reason, "champion_version": version}

    if champion and champion.run_id == run_id:
        return record("retained", "Run is already the champion.")
    if bootstrap and champion:
        return record("rejected", "Bootstrap requires an empty champion alias.")
    if not champion and (not bootstrap or candidate.data.tags.get("configuration") != BASELINE):
        return record("rejected", "Initialize the approved V2 logistic baseline first.")
    if score < QUALITY_FLOOR:
        return record("rejected", f"Validation ROC-AUC is below {QUALITY_FLOOR}.")
    if champion:
        champion_score, champion_sha = validation_evidence(client.get_run(champion.run_id))
        if validation_sha != champion_sha:
            return record("rejected", "Candidate and champion validation checksums differ.")
        if score - champion_score < MIN_IMPROVEMENT:
            return record("rejected", f"Validation ROC-AUC improvement is below {MIN_IMPROVEMENT}.")

    # Resolve and load the complete model before making any change to the alias.
    model_uri = f"runs:/{run_id}/model"
    mlflow.pyfunc.load_model(model_uri)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    existing = next((version for version in versions if version.run_id == run_id), None)
    version = existing or mlflow.register_model(model_uri, MODEL_NAME)
    if client.get_model_version(MODEL_NAME, version.version).status != "READY":
        raise RuntimeError("Model version is not ready for promotion.")
    latest = get_champion(client)
    if (latest.version if latest else None) != previous_version:
        return record("rejected", "Champion changed while preparing promotion.", latest.version if latest else None)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version.version)
    confirmed = get_champion(client)
    if confirmed is None or confirmed.version != version.version:
        raise RuntimeError("Champion alias verification failed.")
    return record("promoted", "Bootstrap baseline approved." if bootstrap else "Validation gates passed.", confirmed.version)
