"""Log verified Phase 1 training exports and manage the MLflow champion."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import mlflow
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml.data import load_splits
from ml.promotion import promote

DATA_DIR = Path("data/prepared")
OUTPUTS = ("v1", "v2", "evaluation", "manifest.json")


def configure_tracking():
    load_dotenv(".env")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    endpoint = urlsplit(uri)
    if endpoint.hostname == "dagshub.com" and endpoint.scheme == "https" and endpoint.path.endswith(".mlflow"):
        if not all(os.environ.get(name) for name in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")):
            raise ValueError("Set MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD for DagsHub.")
    elif not (
        uri.startswith("sqlite:///")
        or (
            endpoint.scheme == "http"
            and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
            and not endpoint.username
        )
    ):
        raise ValueError("Set MLFLOW_TRACKING_URI to a DagsHub HTTPS endpoint, loopback HTTP server or local SQLite URI.")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)


def snapshot_ids():
    paths = [DATA_DIR / f"{name}.dvc" for name in OUTPUTS]
    targets = [path.as_posix() for path in paths]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *targets], check=True, capture_output=True)
    status = subprocess.check_output(
        [sys.executable, "-m", "dvc", "status", "--json", *targets], text=True,
    )
    if json.loads(status):
        raise ValueError("DVC reports modified or missing snapshot data. Restore the committed snapshots first.")
    return {
        name: yaml.safe_load(path.read_text(encoding="utf-8"))["outs"][0]["md5"]
        for name, path in zip(OUTPUTS, paths, strict=True)
    }


def run_metrics(entry):
    metrics = {"threshold": entry["threshold"]}
    for split in ("validation", "test"):
        values = entry[split]
        metrics.update({f"{split}_{key}": value for key, value in values.items() if key != "confusion_matrix"})
        (tn, fp), (fn, tp) = values["confusion_matrix"]
        metrics.update({f"{split}_{key}": value for key, value in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))})
    return metrics


def verify_run(client, run, tags, metrics, params):
    return (
        run.info.status == "FINISHED"
        and all(run.data.tags.get(key) == value for key, value in tags.items())
        and all(key in run.data.metrics and math.isclose(run.data.metrics[key], value)
                for key, value in metrics.items())
        and all(run.data.params.get(key) == str(value) for key, value in params.items())
        and any(artifact.path == "model/MLmodel" for artifact in client.list_artifacts(run.info.run_id, "model"))
        and any(artifact.path == "evaluation/metrics.json"
                for artifact in client.list_artifacts(run.info.run_id, "evaluation"))
    )


def log_runs(run_dir):
    report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    if report["worktree_dirty"] or report["git_head"] != head or status:
        raise ValueError("Train from the current clean Git commit before logging runs.")
    _, manifest = load_splits(DATA_DIR)
    if report["dataset"] != manifest:
        raise ValueError("The run dataset manifest differs from the tracked snapshots.")

    ids = snapshot_ids()
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME") or "ecommerce-purchase-prediction"
    client = MlflowClient()
    experiment = mlflow.set_experiment(experiment_name)
    previous = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' AND tags.git_commit = '{head}'",
    )
    recorded = {}
    for key, entry in report["runs"].items():
        release = entry["dataset_version"]
        model_dir = run_dir / "models" / key
        metadata = mlflow.models.Model.load(str(model_dir / "MLmodel")).metadata
        training_hash = manifest["splits"][release]["sha256"]
        if metadata != {
            "dataset_version": release, "training_sha256": training_hash, "git_head": head,
            "worktree_dirty": False, "threshold": entry["threshold"],
        }:
            raise ValueError(f"{key} model artifact and report provenance differ.")
        tags = {
            "phase": "2",
            "configuration": key,
            "git_commit": head,
            "dataset_version": release,
            "training_sha256": training_hash,
            "validation_sha256": manifest["splits"]["validation"]["sha256"],
            "test_sha256": manifest["splits"]["test"]["sha256"],
            "dvc_training_id": ids[release],
            "dvc_evaluation_id": ids["evaluation"],
            "dvc_manifest_id": ids["manifest.json"],
        }
        metrics = run_metrics(entry)
        params = {"estimator": entry["model"], **entry["hyperparameters"]}
        prior = next((run for run in previous if verify_run(client, run, tags, metrics, params)), None)
        if prior is not None:
            recorded[key] = prior.info.run_id
            continue
        with mlflow.start_run(run_name=key, experiment_id=experiment.experiment_id, tags=tags) as run:
            run_id = run.info.run_id
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(model_dir), artifact_path="model")
            mlflow.log_dict(
                {split: entry[split] for split in ("validation", "test")},
                "evaluation/metrics.json",
            )
        saved = client.get_run(run_id)
        if not verify_run(client, saved, tags, metrics, params):
            raise RuntimeError(f"Run verification failed for {run_id}.")
        recorded[key] = run_id
    return {"experiment": experiment.name, "experiment_id": experiment.experiment_id, "runs": recorded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    log = commands.add_parser("log", help="Log local exports from the current clean commit")
    log.add_argument("--run-dir", type=Path, required=True)
    promotion = commands.add_parser("promote", help="Apply the validation policy to one finished run")
    promotion.add_argument("--run-id", required=True)
    promotion.add_argument("--bootstrap", action="store_true", help="Initialize the approved V2 baseline")
    args = parser.parse_args()
    try:
        configure_tracking()
        if args.command == "log":
            result = log_runs(args.run_dir)
        else:
            result = promote(MlflowClient(), args.run_id, bootstrap=args.bootstrap)
    except (MlflowException, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
