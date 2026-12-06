# Member 1 integration handoff

## Member 2 inference contract

Send one value for each of the seven session-arrival fields. Use the UCI category encodings and these exact field names. The trained V2 categories for the integer fields are shown below.

| Field | JSON type | Values |
| --- | --- | --- |
| `Month` | string | `Jan`, `Feb`, `Mar`, `Apr`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov`, `Dec` |
| `OperatingSystems` | integer | 1–8 |
| `Browser` | integer | 1–8, 10–13 |
| `Region` | integer | 1–9 |
| `TrafficType` | integer | 1–20 |
| `VisitorType` | string | `New_Visitor`, `Returning_Visitor`, `Other` |
| `Weekend` | boolean | `true`, `false` |

Use actual JSON integers and booleans and supply all fields with non-null values. The saved encoder can score unseen categories by ignoring their one-hot contribution. For example, UCI browser code 9 is absent from the V2 training split. Use the documented UCI mappings when adapting application inputs.

```json
{
  "Month": "May",
  "OperatingSystems": 3,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 1,
  "VisitorType": "Returning_Visitor",
  "Weekend": true
}
```

From the repository root, install `ml/requirements.txt` with Python 3.13 for inference. Install `ml/requirements-dev.txt` for DVC, training verification, and tests.

| Environment variable | Purpose |
| --- | --- |
| `MLFLOW_TRACKING_URI` | DagsHub MLflow HTTPS endpoint ending in `.mlflow`. The helper uses it for tracking and the Model Registry. |
| `MLFLOW_TRACKING_USERNAME` | DagsHub username |
| `MLFLOW_TRACKING_PASSWORD` | DagsHub access token |
| `MLFLOW_EXPERIMENT_NAME` | Optional experiment override. The default is `ecommerce-purchase-prediction`. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | DagsHub DVC S3 credentials. Set both to the DagsHub token in the DVC process environment. |

`configure_tracking()` reads MLflow settings from the process environment or the ignored root `.env`. Inject secrets through the deployment environment. The DVC CLI uses the AWS variables from its own environment. [DagsHub project](https://dagshub.com/Martine117/ecommerce-purchase-mlops)

Resolve `ecommerce-purchase-predictor@champion` once and load the resolved numerical version. This ensures that the version reported with a prediction is the version actually loaded, even if the alias moves during the download.

```python
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from ml.tracking import configure_tracking

configure_tracking()
name = "ecommerce-purchase-predictor"
champion = MlflowClient().get_model_version_by_alias(name, "champion")
model = mlflow.pyfunc.load_model(f"models:/{name}/{champion.version}")
row = {
    "Month": "May",
    "OperatingSystems": 3,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 1,
    "VisitorType": "Returning_Visitor",
    "Weekend": True,
}
label = bool(model.predict(pd.DataFrame([row]))[0])
print({"purchase": label, "model_version": champion.version})
```

The pyfunc returns a class label using the saved threshold. For purchase probability, load the same numerical URI with `mlflow.sklearn.load_model` and use `predict_proba(frame)[:, 1]`. Keep the version alongside the loaded model and include it in prediction responses or logs.

The handoff sample returned `{"purchase": false, "model_version": "1"}` in a live DagsHub check. The validation command below reproduced ROC-AUC `0.6849757537229322` for that version.

## Member 3 data reproduction and promotion

Clone the branch and install `ml/requirements-dev.txt`. Set the DVC credentials as shown in the [data guide](README_data.md#restore-from-dagshub-storage), then run these PowerShell commands from the repository root. The pull restores V1, V2, fixed validation and test files, and the manifest. The validation command checks DVC status, provenance, checksums, schema, counts and split isolation.

```powershell
$py = ".venv/Scripts/python.exe"
$env:PYTHONUTF8 = "1"
& $py -m dvc pull -r dagshub
if ($LASTEXITCODE -ne 0) { throw "DVC pull failed" }
& $py -m dvc status
& $py -c "from ml.tracking import snapshot_ids; from ml.data import load_splits; from pathlib import Path; print(snapshot_ids()); load_splits(Path('data/prepared')); print('Dataset validated')"
if ($LASTEXITCODE -ne 0) { throw "Dataset validation failed" }
```

Train on a clean Git checkout and choose a new output directory for each training invocation. The trainer fits four candidates and selects by fixed validation ROC-AUC. The log command verifies the data and commit provenance and returns the candidate run IDs.

```powershell
& $py -m ml.train --data data/prepared --output artifacts/member3-candidate
if ($LASTEXITCODE -ne 0) { throw "Candidate training failed" }
& $py -m ml.tracking log --run-dir artifacts/member3-candidate
if ($LASTEXITCODE -ne 0) { throw "Candidate logging failed" }
```

Evaluate the current champion on the same fixed validation set. This command resolves the version, verifies the run's validation checksum against the pulled snapshot, and recomputes metrics using the version's saved model and threshold.

```powershell
@'
import json
from pathlib import Path

import mlflow.sklearn
from mlflow import MlflowClient

from ml.data import FEATURES, TARGET, load_splits
from ml.tracking import configure_tracking
from ml.train import evaluate

configure_tracking()
name = "ecommerce-purchase-predictor"
client = MlflowClient()
champion = client.get_model_version_by_alias(name, "champion")
run = client.get_run(champion.run_id)
splits, manifest = load_splits(Path("data/prepared"))
if run.data.tags.get("validation_sha256") != manifest["splits"]["validation"]["sha256"]:
    raise ValueError("Champion and local validation checksums differ")
validation = splits["validation"]
model = mlflow.sklearn.load_model(f"models:/{name}/{champion.version}")
metrics = evaluate(model, validation.loc[:, list(FEATURES)], validation[TARGET])
print(json.dumps({"version": champion.version, "run_id": champion.run_id, "validation": metrics}, indent=2))
'@ | & $py -
```

To apply the gates, set `$candidateRunId` to the chosen run ID returned by the log command. This command can move the shared alias. Run it with a single promotion writer.

```powershell
& $py -m ml.tracking promote --run-id $candidateRunId
```

- **Accepted.** A finished candidate must have finite validation ROC-AUC of at least 0.65, use the incumbent's exact validation checksum, and improve validation ROC-AUC by at least 0.01 absolute. Its artifact must load and its registered version must be `READY`. The command checks the incumbent again before writing and reads back the resulting alias. A local fixture promoted 0.70 to 0.71 at the exact cutoff.
- **Rejected or retained.** A candidate that misses the score, improvement, or split gate leaves the incumbent in place. V2 random forest scored 0.6782 against V2 logistic at 0.6850 and was rejected in the local verification. Running promotion for the current champion returns `retained`. Decisions and reasons are recorded as run tags. Test metrics are reported separately and play no role in promotion.
- **Bootstrap.** `--bootstrap` initializes an empty alias with the approved `v2-logistic` baseline when it passes the floor and the artifact loads. The shared DagsHub registry is already bootstrapped.

## Refresh and rollback ownership

The existing registry interfaces are `MlflowClient.get_model_version_by_alias` for version discovery, `mlflow.pyfunc.load_model` with a numerical URI for loading, and `python -m ml.tracking promote` for gated updates. MLflow also exposes `MlflowClient.set_registered_model_alias` for an authorized operator to repoint an alias to a known-good version after verifying that version is ready and loadable. The project currently has no dedicated refresh endpoint, rollback command, or scheduled retraining workflow.

Member 3 still needs to implement the workflow that resolves the alias, loads and smoke-tests a new numerical version before switching traffic, and retains the last working model on a refresh failure. Implement an authorized, audited rollback that restores a verified version and triggers the same refresh path. Coordinate the runtime reload interface with Member 2 so model and version are swapped together and surfaced in telemetry.
