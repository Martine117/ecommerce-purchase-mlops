"""Fit fixed model configurations and evaluate both local dataset releases."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.data import FEATURES, SEED, TARGET, load_splits


def build_models():
    estimators = {
        "logistic": LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20, max_features=0.5,
            random_state=SEED, n_jobs=1,
        ),
    }
    return {
        name: Pipeline([
            ("encode", OneHotEncoder(handle_unknown="ignore")),
            ("classifier", FixedThresholdClassifier(estimator, response_method="predict_proba")),
        ])
        for name, estimator in estimators.items()
    }


def choose_threshold(labels, scores):
    """Maximize validation F1, breaking ties toward the highest threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(model, features, labels):
    scores = model.predict_proba(features)[:, 1]
    predictions = model.predict(features)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0,
    )
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[False, True]).tolist(),
    }


def save_model(model, path, example, metadata):
    dependencies = ["numpy", "pandas", "scikit-learn", "mlflow-skinny", "scipy", "cloudpickle"]
    mlflow.sklearn.save_model(
        sk_model=model,
        path=str(path),
        serialization_format="cloudpickle",
        signature=infer_signature(example, model.predict(example)),
        input_example=example,
        pip_requirements=[f"{name}=={version(name)}" for name in dependencies],
        metadata=metadata,
    )


def train(data_dir, output):
    if output.exists():
        raise FileExistsError(output)
    splits, manifest = load_splits(data_dir)
    features = list(FEATURES)
    validation = splits["validation"]
    test = splits["test"]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parents[1], text=True,
    )
    results = {"git_head": commit, "worktree_dirty": bool(status), "dataset": manifest, "runs": {}}
    models = {}

    for release in ("v1", "v2"):
        training = splits[release]
        for name, model in build_models().items():
            run = f"{release}-{name}"
            model.fit(training.loc[:, features], training[TARGET])
            scores = model.predict_proba(validation.loc[:, features])[:, 1]
            threshold = choose_threshold(validation[TARGET], scores)
            model.set_params(classifier__threshold=threshold)
            results["runs"][run] = {
                "dataset_version": release,
                "model": name,
                "hyperparameters": model.named_steps["classifier"].estimator.get_params(),
                "threshold": threshold,
                "validation": evaluate(model, validation.loc[:, features], validation[TARGET]),
            }
            models[run] = model

    # Select by validation ROC-AUC. Dict insertion order favors V1 and then the baseline for exact ties.
    runs = results["runs"]
    results["validation_selection"] = max(runs, key=lambda run: runs[run]["validation"]["roc_auc"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        (staged / "models").mkdir(parents=True)
        for run, model in models.items():
            metrics = runs[run]
            metrics["test"] = evaluate(model, test.loc[:, features], test[TARGET])
            release = metrics["dataset_version"]
            save_model(
                model, staged / "models" / run, splits[release].loc[:, features].head(3),
                {
                    "threshold": metrics["threshold"],
                    "dataset_version": release,
                    "training_sha256": manifest["splits"][release]["sha256"],
                    "git_head": commit,
                    "worktree_dirty": bool(status),
                },
            )
        (staged / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase1"))
    args = parser.parse_args()
    results = train(args.data, args.output)
    print(f"Validation selection: {results['validation_selection']}")
    print(f"Metrics and MLflow models saved to {args.output}")


if __name__ == "__main__":
    main()
