"""Continuous training: validate a DVC release, score the champion, retrain, apply gates, promote or retain.

    python -m ml.ct --dataset-version v2 --model-name ecommerce-purchase-demo

Gates (fixed before evaluation, higher is better): held-out test ROC-AUC >= QUALITY_FLOOR and,
when a champion exists, candidate >= champion + MIN_IMPROVEMENT on the same test rows.
"""

import argparse
import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml.data import FEATURES, TARGET, load_splits
from ml.promotion import CHAMPION_ALIAS, MIN_IMPROVEMENT, QUALITY_FLOOR
from ml.tracking import configure_tracking
from ml.train import build_models, choose_threshold, evaluate, save_model

DATA_DIR = Path("data/prepared")
EVAL_SPLIT = "test"  # held out: never used for fitting or threshold tuning
METRIC = "roc_auc"  # higher is better
EXPERIMENT = "ecommerce-purchase-ct"


def gate(candidate_score, champion_score=None):
    """Return (passes, reason) for the fixed promotion rule."""
    candidate = Decimal(str(candidate_score))
    if candidate < QUALITY_FLOOR:
        return False, f"candidate {candidate:.4f} is below the quality floor {QUALITY_FLOOR}"
    if champion_score is None:
        return True, f"baseline {candidate:.4f} meets the quality floor {QUALITY_FLOOR}"
    gain = candidate - Decimal(str(champion_score))
    if gain < MIN_IMPROVEMENT:
        return False, f"improvement {gain:+.4f} is below the minimum {MIN_IMPROVEMENT}"
    return True, f"improvement {gain:+.4f} meets the minimum {MIN_IMPROVEMENT}"


def find_champion(client, name):
    try:
        return client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException as error:
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def dvc_ids():
    return {
        path.name.removesuffix(".dvc"): yaml.safe_load(path.read_text(encoding="utf-8"))["outs"][0]["md5"]
        for path in DATA_DIR.glob("*.dvc")
    }


def training_profile(frame):
    """Share of each category per feature, used later as the drift reference."""
    return {name: frame[name].astype(str).value_counts(normalize=True).round(6).to_dict() for name in FEATURES}


def report(decision, reason, version):
    mlflow.set_tags({
        "decision": decision,
        "decision_reason": reason,
        "champion_version_after": str(version or "none"),
    })
    print(f"DECISION: {decision} | champion version: {version} | {reason}")
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"decision={decision}\nchampion_version={version or ''}\n")
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"### CT decision: **{decision}**\n\n- Champion version: `{version}`\n- Reason: {reason}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True, choices=["v1", "v2"])
    parser.add_argument("--model-name", default="ecommerce-purchase-demo")
    parser.add_argument("--candidate", default="logistic", choices=["logistic", "random_forest"])
    parser.add_argument("--force-retrain", action="store_true", help="Controlled test: retrain on the same release")
    args = parser.parse_args()

    # 1. Validate the release fetched by `dvc pull`: columns, labels, checksums, no train/test overlap.
    try:
        splits, manifest = load_splits(DATA_DIR)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"DATA VALIDATION FAILED, nothing was changed: {error}")
    features = list(FEATURES)
    training = splits[args.dataset_version]
    validation = splits["validation"]
    evaluation = splits[EVAL_SPLIT]

    configure_tracking()
    client = MlflowClient()
    mlflow.set_experiment(EXPERIMENT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    ids = dvc_ids()

    with mlflow.start_run(run_name=f"ct-{args.dataset_version}-{args.candidate}") as run:
        run_id = run.info.run_id
        mlflow.set_tags({
            "pipeline": "continuous-training",
            "model_name": args.model_name,
            "candidate": args.candidate,
            "git_commit": commit,
            "dataset_version": args.dataset_version,
            "training_sha256": manifest["splits"][args.dataset_version]["sha256"],
            "evaluation_split": EVAL_SPLIT,
            "evaluation_sha256": manifest["splits"][EVAL_SPLIT]["sha256"],
            "dvc_training_id": ids.get(args.dataset_version, "unknown"),
            "dvc_evaluation_id": ids.get("evaluation", "unknown"),
            "dvc_manifest_id": ids.get("manifest.json", "unknown"),
        })
        mlflow.log_params({
            "metric": f"{EVAL_SPLIT}_{METRIC}",
            "higher_is_better": True,
            "quality_floor": str(QUALITY_FLOOR),
            "min_improvement": str(MIN_IMPROVEMENT),
        })

        # 2. Score the current champion on the held-out rows and apply the retraining rule.
        champion = find_champion(client, args.model_name)
        champion_score = None
        reasons = []
        if champion is None:
            reasons.append("no champion yet: establish the baseline")
        else:
            mlflow.set_tag("champion_version_before", champion.version)
            served = mlflow.sklearn.load_model(f"models:/{args.model_name}/{champion.version}")
            champion_score = evaluate(served, evaluation.loc[:, features], evaluation[TARGET])[METRIC]
            mlflow.log_metric(f"champion_{EVAL_SPLIT}_{METRIC}", champion_score)
            trained_on = champion.tags.get("dataset_version")
            if trained_on != args.dataset_version:
                reasons.append(f"new dataset version ({trained_on} -> {args.dataset_version})")
            if Decimal(str(champion_score)) < QUALITY_FLOOR:
                reasons.append(f"champion dropped below the floor {QUALITY_FLOOR}")
            if args.force_retrain:
                reasons.append("forced retrain (controlled retention test)")
        if not reasons:
            report("no-retrain", "champion already trained on this release and above the floor", champion.version)
            return
        mlflow.set_tag("retrain_reasons", "; ".join(reasons))

        # 3. Train a candidate on the selected release; tune its threshold on validation only.
        model = build_models()[args.candidate]
        model.fit(training.loc[:, features], training[TARGET])
        threshold = choose_threshold(validation[TARGET], model.predict_proba(validation.loc[:, features])[:, 1])
        model.set_params(classifier__threshold=threshold)
        results = {
            "validation": evaluate(model, validation.loc[:, features], validation[TARGET]),
            EVAL_SPLIT: evaluate(model, evaluation.loc[:, features], evaluation[TARGET]),
        }
        candidate_score = results[EVAL_SPLIT][METRIC]
        mlflow.log_param("threshold", threshold)
        estimator = model.named_steps["classifier"].estimator
        mlflow.log_params({f"hp_{key}": value for key, value in estimator.get_params().items()})
        for split, values in results.items():
            mlflow.log_metrics({f"candidate_{split}_{k}": v for k, v in values.items() if k != "confusion_matrix"})
        mlflow.log_dict(results, "evaluation/metrics.json")
        mlflow.log_dict(training_profile(training), "training-profile.json")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model"
            save_model(model, path, training.loc[:, features].head(3), {
                "threshold": threshold,
                "dataset_version": args.dataset_version,
                "training_sha256": manifest["splits"][args.dataset_version]["sha256"],
                "git_head": commit,
                "worktree_dirty": False,
            })
            mlflow.log_artifacts(str(path), artifact_path="model")

        # Compare on the same held-out rows with the fixed gates.
        passed, reason = gate(candidate_score, champion_score)
        if not passed:
            if champion is None:
                report("rejected", f"baseline rejected: {reason}", None)
            else:
                report("retained", f"kept champion v{champion.version}: {reason}", champion.version)
            return

        # 4. Register the candidate, tag it approved and move the champion alias.
        version = mlflow.register_model(f"runs:/{run_id}/model", args.model_name).version
        for _ in range(60):
            if client.get_model_version(args.model_name, version).status == "READY":
                break
            time.sleep(2)
        else:
            raise RuntimeError("Registered model version never became READY.")
        for key, value in {
            "approved": "true",
            "dataset_version": args.dataset_version,
            "approval_run_id": run_id,
            "git_commit": commit,
            f"{EVAL_SPLIT}_{METRIC}": f"{candidate_score:.6f}",
        }.items():
            client.set_model_version_tag(args.model_name, version, key, value)
        client.set_registered_model_alias(args.model_name, CHAMPION_ALIAS, version)
        if find_champion(client, args.model_name).version != str(version):
            raise RuntimeError("Champion alias verification failed.")
        report("promoted", f"v{version} promoted: {reason}", version)


if __name__ == "__main__":
    main()