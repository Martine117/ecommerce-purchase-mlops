"""CONTROLLED TEST ONLY: register a deliberately degraded champion for the demo model.

Simulates a champion whose quality dropped (labels shuffled, so it has no real signal).
The next CT run must detect the drop, retrain and promote a better candidate.
Tagged approved=false and controlled_test=true, so rollback refuses to return to it.

    python -m ml.controlled_degrade
"""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from mlflow import MlflowClient

from ml.ct import EXPERIMENT
from ml.data import FEATURES, TARGET, load_splits
from ml.promotion import CHAMPION_ALIAS
from ml.tracking import configure_tracking
from ml.train import build_models, evaluate, save_model

NAME = "ecommerce-purchase-demo"


def main():
    splits, _ = load_splits(Path("data/prepared"))
    features = list(FEATURES)
    training = splits["v1"].copy()
    training[TARGET] = np.random.default_rng(0).permutation(training[TARGET].to_numpy())
    model = build_models()["logistic"].fit(training.loc[:, features], training[TARGET])
    test = splits["test"]
    score = evaluate(model, test.loc[:, features], test[TARGET])["roc_auc"]

    configure_tracking()
    client = MlflowClient()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="controlled-degraded-champion") as run:
        mlflow.set_tags({"pipeline": "controlled-test", "controlled_test": "true",
                         "dataset_version": "v1-shuffled-labels"})
        mlflow.log_metric("test_roc_auc", score)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model"
            save_model(model, path, training.loc[:, features].head(3), {"controlled_test": True})
            mlflow.log_artifacts(str(path), artifact_path="model")
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", NAME).version

    for _ in range(60):
        if client.get_model_version(NAME, version).status == "READY":
            break
        time.sleep(2)
    for key, value in {"approved": "false", "controlled_test": "true",
                       "dataset_version": "v1-shuffled-labels"}.items():
        client.set_model_version_tag(NAME, version, key, value)
    client.set_registered_model_alias(NAME, CHAMPION_ALIAS, version)
    print(f"CONTROLLED TEST: {NAME} champion -> degraded v{version}, test ROC-AUC {score:.4f}")


if __name__ == "__main__":
    main()