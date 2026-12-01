# Dataset and reproducibility

## Source

Sakar, C. and Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, dataset 468. The data is licensed under Creative Commons Attribution 4.0 International. [UCI dataset and license](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) · [DOI](https://doi.org/10.24432/C5F88Q)

The source snapshot is the official ZIP's `online_shoppers_intention.csv`. Preparation requires CSV SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`. The target `Revenue` records whether the session ended in a purchase.

## Prediction point and feature contract

Score at session arrival, after device, acquisition and visitor context are available and before page interaction or checkout. The pipeline consumes these seven columns using the UCI encodings.

| Columns | Input type |
| --- | --- |
| `Month`, `VisitorType` | Strings using UCI categories |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Integer category codes |
| `Weekend` | Boolean |

The six page count and duration columns reflect activity accumulated across the recorded session. The snapshot cannot reconstruct their values at arrival. `BounceRates` and `ExitRates` are analytics aggregates without point-in-time provenance. `PageValues` incorporates transaction-derived values. `SpecialDay` follows a retailer-specific calendar and business rule that the released data does not specify sufficiently to reproduce at inference. Those ten fields are validated in the source and excluded from model inputs. `Revenue` is used only as the label and `row_id` is used only for provenance and split checks.

The arrival-time contract assumes that the serving system can map device, region, acquisition and visitor signals to compatible category codes. The CSV has no event stream or session timestamps for a forward-in-time split, so these results estimate generalization to withheld arrival profiles within the same UCI snapshot.

## Dataset releases

The preparation command validates the full schema, CSV shape, typed fields, missing values, numeric bounds and boolean labels. It hashes the canonical full source rows with SHA-256 to obtain order-independent IDs and collapses identical full rows. The source lacks session identifiers, so this treats indistinguishable records conservatively. Rows with different labels keep distinct IDs.

The split uses seed `468`. Stratified group folds keep identical seven-feature profiles in a single partition, with one fold for validation, one for test and three for the V2 training pool. Group sizes can make fold sizes differ. V1 uses a stratified two-thirds sample of V2. V2 simulates the arrival of additional labeled training rows from the static source. The releases share the same validation and held-out test files. V1 is an unchanged strict subset of V2. Preparation checks for row-ID and input-profile overlap between V2, validation and test.

UCI supplied 12,330 rows. Preparation removed 125 exact duplicates, leaving 12,205 rows. V2 adds 2,427 training rows to V1, including 376 purchases.

| Split | Rows | Purchases | CSV SHA-256 |
| --- | ---: | ---: | --- |
| V1 train | 4,852 | 752 | `3063c6166dfdcc3e04440cdbe631c1c8988f65ca4617001e966954c962ff763a` |
| V2 train | 7,279 | 1,128 | `a0fa9fff4339629a3a41477ff1535f2289dba7666d3deb40e8f20fd16905eb28` |
| Fixed validation | 2,215 | 349 | `7f299428c4337544f241fbf40296579f2aed0bd58ed973a22bb6964daa5ae891` |
| Fixed test | 2,711 | 431 | `229525c8e60155f276eb10dea41d677ec90a99388ceca30da541a4edd32dd110` |

## Run locally

From the repository root in PowerShell with Python 3.13, using new directories for each preparation or training run.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r ml/requirements-dev.txt
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip" -OutFile data/raw/uci-468.zip
Expand-Archive -Path data/raw/uci-468.zip -DestinationPath data/raw -Force
.venv/Scripts/python.exe -m ml.data
.venv/Scripts/python.exe -m ml.train
.venv/Scripts/python.exe -m pytest -q
```

On Linux or macOS, use `.venv/bin/python` and extract the same UCI ZIP into `data/raw/`. To repeat without replacing files, use `ml.data --output data/repeat` and `ml.train --data data/repeat --output artifacts/repeat`. Both commands validate inputs before publishing their output directories.

## DVC and Azure handoff

The prepared layout has separate `v1/`, `v2/` and `evaluation/` directories and a manifest with source and file checksums. Git ignores the data and artifact paths. In Phase 2, initialize DVC on the integration path, record the preparation outputs in root-level `dvc.yaml` and `dvc.lock`, and push the cached data to a team-authorized Azure Blob remote. Record the DVC identifiers alongside the source SHA-256 and the Phase 1 code revision. Keep Azure credentials in local or CI secrets.
