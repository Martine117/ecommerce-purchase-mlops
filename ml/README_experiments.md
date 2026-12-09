# Experiments

## Protocol

The primary metric is ROC-AUC because the arrival-time score should rank likely purchasers across operating thresholds. Report average precision as PR-AUC to show how ranking performs on the minority purchase class. The reported precision, recall, F1 and confusion matrix use a threshold that maximizes validation F1, with ties resolved toward the highest threshold. The training code selects a configuration by validation ROC-AUC before evaluating the four predefined runs on the held-out test set.

- **Baseline** uses one-hot encoding and L2-regularized logistic regression with scikit-learn defaults except for the iteration cap and seed.
- **Candidate** uses the same feature inputs with a 300-tree random forest. Tree splits can model nonlinear interactions between arrival fields. Maximum depth 8 and minimum leaf size 20 regularize uncommon context combinations.
- Each configuration is fit separately on V1 and V2. The encoder is fit on the corresponding training release. Unknown categories are ignored for that field at inference.

## Measured results

The matrices use `[[TN, FP], [FN, TP]]`. Thresholds shown here are rounded. The exported models retain full precision.

### Validation (2,215 rows)

| Run | Threshold | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1 | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v1-logistic | 0.2083 | 0.6717 | 0.2542 | 0.2864 | 0.4957 | 0.3631 | `[[1435, 431], [176, 173]]` |
| v1-random_forest | 0.1374 | 0.6685 | 0.2519 | 0.2334 | 0.7135 | 0.3517 | `[[1048, 818], [100, 249]]` |
| v2-logistic | 0.2156 | 0.6850 | 0.2622 | 0.2960 | 0.4928 | 0.3699 | `[[1457, 409], [177, 172]]` |
| v2-random_forest | 0.1712 | 0.6782 | 0.2506 | 0.2560 | 0.6103 | 0.3607 | `[[1247, 619], [136, 213]]` |

### Held-out test (2,711 rows)

| Run | Threshold | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1 | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v1-logistic | 0.2083 | 0.6590 | 0.2472 | 0.2541 | 0.4316 | 0.3199 | `[[1734, 546], [245, 186]]` |
| v1-random_forest | 0.1374 | 0.6595 | 0.2482 | 0.2207 | 0.7425 | 0.3402 | `[[1150, 1130], [111, 320]]` |
| v2-logistic | 0.2156 | 0.6592 | 0.2483 | 0.2648 | 0.4246 | 0.3262 | `[[1772, 508], [248, 183]]` |
| v2-random_forest | 0.1712 | 0.6665 | 0.2528 | 0.2298 | 0.6543 | 0.3402 | `[[1335, 945], [149, 282]]` |

**Phase 1 selection:** V2 logistic regression, with validation ROC-AUC 0.6850 and held-out ROC-AUC 0.6592. V2 random forest had the highest test ROC-AUC (0.6665) and gave higher recall at lower precision, but its validation ROC-AUC was lower than V2 logistic regression. The test result did not change the validation-based selection. The observed separation is limited. The test purchase prevalence was 15.9%, compared with average precision of 24.8% for the selected model.

## Local MLflow artifacts

See the [dataset documentation](README_data.md). Training writes four MLflow model directories under `artifacts/phase1/models/` and a `metrics.json` containing validation and test results, thresholds, model parameters, dataset checksums and Git provenance. Each export includes the fitted encoder, estimator, validation threshold, schema signature, and a training input example. Load local exports produced by this project in the pinned environment.

```python
import mlflow.pyfunc
import mlflow.sklearn
import pandas as pd

path = "artifacts/phase1/models/v1-logistic"
example_dataframe = pd.DataFrame([{
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}])
predictor = mlflow.pyfunc.load_model(path)
labels = predictor.predict(example_dataframe)  # Boolean array, one value per session
pipeline = mlflow.sklearn.load_model(path)
purchase_scores = pipeline.predict_proba(example_dataframe)[:, 1]
```

Use the [arrival-time schema](README_data.md#prediction-point-and-feature-contract) for the input DataFrame. The saved threshold applies to the labels returned by both flavors.

## Shared MLflow tracking and registry

Use the **Remote -> Experiments** settings in the existing DagsHub repository to find its tracking URI. Copy `.env.example` to the ignored `.env` and supply `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` with the HTTPS tracking URI, DagsHub username, and access token. You can also set them in the process environment. Set `MLFLOW_EXPERIMENT_NAME` to override the default `ecommerce-purchase-prediction`. The commands use the selected tracking endpoint for the registry as well.

After restoring or rebuilding the DVC snapshots, run from a clean Git checkout. Pick a new output directory.

```powershell
$env:PYTHONUTF8 = "1"
.venv/Scripts/python.exe -m ml.train --output artifacts/phase2
.venv/Scripts/python.exe -m ml.tracking log --run-dir artifacts/phase2
.venv/Scripts/python.exe -m ml.tracking promote --run-id "<V2-logistic-run-id>" --bootstrap
.venv/Scripts/python.exe -m ml.tracking promote --run-id "<candidate-run-id>"
```

The log command verifies the snapshot manifest and DVC status. It records four runs with model parameters, thresholds, validation and test metrics and confusion matrix counts, Git SHA, DVC IDs, the complete MLflow model directory, and `evaluation/metrics.json`. It reads back the finished run and its artifact listing before returning each run ID. The promotion command loads the model artifact before assigning the alias and reads back the version after assignment. In DagsHub, verify each run under **Experiments** and the version and alias under **Model Registry**. [DagsHub MLflow setup](https://dagshub.com/docs/integration_guide/mlflow_tracking/)

For a local rehearsal, use the development requirements and start the server in a separate PowerShell session from the repository root.

```powershell
New-Item -ItemType Directory -Force .cache | Out-Null
.venv/Scripts/python.exe -m mlflow server --host 127.0.0.1 --port 5500 --workers 1 --backend-store-uri sqlite:///.cache/phase2-mlflow.db --artifacts-destination .cache/phase2-mlflow-artifacts
```

Set `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5500"` in the shell where you train, log and promote. Use `PYTHONUTF8=1` as shown above so MLflow run links can be printed in PowerShell. The database and model artifacts stay under the ignored `.cache` directory.

## Promotion policy (Phase 1 bootstrap)

The model is registered as `ecommerce-purchase-predictor`. Bootstrap explicitly approves the validation-selected V2 logistic baseline if its validation ROC-AUC is at least **0.65** and the artifact can be loaded. Once initialized, a candidate must meet the same floor and improve validation ROC-AUC by at least **0.01 absolute** over the current champion, using the same validation CSV checksum. The Phase 1 policy uses validation metrics for promotion; continuous training (below) uses the held-out test split instead, because validation was already used for selection and thresholds.

Run promotion from one authorized writer at a time because MLflow alias updates do not provide an atomic compare-and-set operation. An eligible model must be ready before the alias is switched, and the tool checks that the prior alias is still current immediately before switching. Failed quality or split checks retain the existing version. Decisions and reasons are recorded on the evaluated run. V2 random forest's measured validation ROC-AUC of 0.6782 is below the baseline's 0.6850, so it does not meet the promotion threshold.

## Local verification

MLflow 3.11.1 logged the following runs to local experiment `1` from commit `d6eb21db4f75699e32a89dd18946c760993eb469`.

| Configuration | Run ID | Validation ROC-AUC |
| --- | --- | ---: |
| V1 logistic | `d58a3b0782cf41bf9f9fcde3044b63a2` | 0.6717 |
| V1 random forest | `d97d38ae156d48afbf096b59d65c657e` | 0.6685 |
| V2 logistic | `f1f5ce665306437faddb9a4c7ff43c58` | 0.6850 |
| V2 random forest | `068c044447d9462d96d813b420cbba3f` | 0.6782 |

The V2 logistic baseline became version `1` of `ecommerce-purchase-predictor`. The `champion` alias resolved to that version, and the model loaded through the alias and predicted on validation rows. The V2 random forest candidate was rejected, and retrying the champion returned `retained`.

The separate local registry model `ecommerce-purchase-predictor-promotion-check` verified the acceptance path with fixture metrics and a loadable baseline artifact. The candidate's validation ROC-AUC went from 0.70 to 0.71 while the fixture test ROC-AUC fell from 0.99 to 0.01. Both versions reached `READY`, the alias advanced from `1` to `2`, and retrying version `2` retained it. The fixture runs were `b81e0eec78bd43409625fc7aeab7e7a5` and `f8ba9af5f4344ab7b38caab7591610b8`.

The full suite passed 30 tests during local verification.

## DagsHub verification

The four configurations were retrained from commit `7bc6006de6037f8243f110afc632bb5e3641e8c5`. The new runs finished in DagsHub experiment `0`, with the same metrics as the local rehearsal. Parameters, metrics, provenance tags, model files and evaluation artifacts were verified through the remote API. [DagsHub experiment](https://dagshub.com/Martine117/ecommerce-purchase-mlops.mlflow/#/experiments/0)

| Configuration | DagsHub run ID |
| --- | --- |
| V1 logistic | `89e4221f9c474697a07a107ff22df7fa` |
| V1 random forest | `8cc41149d70240d687293dae8005c716` |
| V2 logistic | `c564247039ae46ca8ebeafb8696f7e36` |
| V2 random forest | `870a8d37ef524b74b3de58964f483d30` |

The remote registry had no champion before bootstrap. V2 logistic led validation at 0.6850 ROC-AUC, passed the 0.65 floor, and used the fixed validation checksum. Version `1` of `ecommerce-purchase-predictor` reached `READY` with the `champion` alias. Loading by alias matched the local export's predictions on all 20 checked validation rows.

The full suite passed 31 tests after the DagsHub integration changes. The snapshots were later moved to the Azure Blob Storage remote (see [README_data.md](README_data.md#azure-blob-storage-default-remote)).

## Continuous training (Phase 3)

`ml/ct.py`, run by the `continuous-training` workflow, reuses the Phase 1 data validation, model configurations, threshold rule and promotion constants.

- **Primary metric:** ROC-AUC on the fixed **held-out test** split, higher is better. In Phase 1 the validation split selected the configuration and the thresholds, so it is no longer independent evidence. In CT the validation split only tunes the candidate's threshold, and both champion and candidate are scored on the same test rows, which neither model saw during fitting or tuning. The test scores in this file were visible during Phase 1 reporting, so CT results are a demonstration of the mechanism rather than independent proof of model quality.
- **Retraining rule:** retrain when there is no champion, when the selected dataset version differs from the champion's `dataset_version` tag, or when the champion scores below the 0.65 floor.
- **Gates, fixed before any CT run:** candidate test ROC-AUC >= **0.65**, and >= champion + **0.01** absolute when a champion exists.
- **Logged per run:** Git SHA, dataset version, training and evaluation checksums, DVC IDs, hyperparameters, threshold, candidate and champion metrics, model artifact, `evaluation/metrics.json`, `training-profile.json`, retraining reasons, decision and the champion version before and after. Promoted versions are tagged `approved=true`, `dataset_version`, `approval_run_id` and `git_commit`.

### Demonstration on `ecommerce-purchase-demo`

Production (`ecommerce-purchase-predictor`, version 1) was not changed.

| Step | Decision | Detail |
| --- | --- | --- |
| CT v1, logistic | Promoted v1 | No champion; baseline test ROC-AUC 0.6590 >= 0.65 |
| CT v2, logistic | Retained v1 | Retrained on v2; 0.6592 is +0.0002, below +0.01 |
| Controlled test | Champion -> v2 | `ml/controlled_degrade.py`: logistic model on v1 with shuffled labels, test ROC-AUC 0.5269, tagged `approved=false`, `controlled_test=true` |
| CT v2, logistic | Promoted v3 | Champion below the floor and new dataset version; candidate 0.6592, +0.1323 |
| Rollback to 1, then to 3 | Verified | Fresh container served the expected version each time; rollback to unapproved v2 is refused |

On real data the largest possible v2 gain over the v1 champion is +0.0075 (v2 random forest 0.6665), below the fixed minimum, so the gates were not changed and promotion is demonstrated with the labelled controlled test, as the assignment allows.
