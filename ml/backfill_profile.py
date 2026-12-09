"""One-off: give an existing registered version a training profile and approval tags.

    python -m ml.backfill_profile --model-name ecommerce-purchase-predictor --version 1
"""

import argparse

from mlflow import MlflowClient

from ml.ct import DATA_DIR, training_profile
from ml.data import load_splits
from ml.tracking import configure_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    configure_tracking()
    client = MlflowClient()
    version = client.get_model_version(args.model_name, args.version)
    dataset_version = client.get_run(version.run_id).data.tags.get("dataset_version")
    if dataset_version not in ("v1", "v2"):
        raise SystemExit(f"Run {version.run_id} has no usable dataset_version tag: {dataset_version}")

    splits, _ = load_splits(DATA_DIR)
    client.log_dict(version.run_id, training_profile(splits[dataset_version]), "training-profile.json")
    for key, value in {"approved": "true", "dataset_version": dataset_version,
                       "approval_run_id": version.run_id}.items():
        client.set_model_version_tag(args.model_name, args.version, key, value)
    print(f"{args.model_name} v{args.version}: profile from {dataset_version} logged to run {version.run_id}")


if __name__ == "__main__":
    main()
