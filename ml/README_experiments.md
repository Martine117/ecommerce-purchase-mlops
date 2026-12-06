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
| v1-random_forest | 0.1374 | 0.6595 | 0.2482 | 0.2207 | 0.7425 | 0.3402 | `[[1150,