"""Move the champion alias back to an earlier approved version and record it in MLflow.

    python -m ml.rollback --model-name ecommerce-purchase-demo --version 1
"""

import argparse
import os

import mlflow
from mlflow import MlflowClient

from ml.ct import EXPERIMENT, find_champion
from ml.promotion import CHAMPION_ALIAS
from ml.tracking import configure_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    configure_tracking()
    client = MlflowClient()
    target = client.get_model_version(args.model_name, args.version)
    if target.tags.get("approved") != "true":
        raise SystemExit(f"Version {args.version} is not tagged approved=true; refusing to roll back to it.")
    current = find_champion(client, args.model_name)
    before = current.version if current else "none"

    client.set_registered_model_alias(args.model_name, CHAMPION_ALIAS, args.version)
    if find_champion(client, args.model_name).version != str(args.version):
        raise RuntimeError("Champion alias verification failed.")

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"rollback-v{before}-to-v{args.version}"):
        mlflow.set_tags({
            "pipeline": "rollback",
            "model_name": args.model_name,
            "from_version": before,
            "to_version": args.version,
            "actor": os.getenv("GITHUB_ACTOR", "local"),
        })
    print(f"ROLLBACK: {args.model_name} champion v{before} -> v{args.version}")
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"champion_version={args.version}\n")


if __name__ == "__main__":
    main()