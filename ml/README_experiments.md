# Phase 1 experiments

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

See the [execution commands](README_data.md#run-locally). Training writes four MLflow model directories under `artifacts/phase1/models/` and a `metrics.json` containing validation and test results, thresholds, model parameters, dataset checksums and Git provenance. Each export includes the fitted encoder, estimator, validation threshold, schema signature, and a training input example. Load local exports produced by this project in the pinned environment.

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

## Phase 2 handoff

Connect a shared MLflow Tracking server and Model Registry. Log each run's Git SHA, DVC hash, release, hyperparameters, metrics, threshold and model artifact. Before evaluating future candidates for promotion, define a minimum ROC-AUC and required improvement over the current champion on the same held-out data. Record the approved model version and promotion decision, then verify the `champion` alias and rollback against the serving contract.
