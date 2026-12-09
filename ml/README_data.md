# Dataset and reproducibility

## Source

Sakar, C. and Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, dataset 468. The data is licensed under Creative Commons Attribution 4.0 International. [UCI dataset and license](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) - [DOI](https://doi.org/10.24432/C5F88Q)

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

## Azure Blob Storage (default remote)

The default DVC remote is `azure`: storage account `wut2026`, container `dvc`, team folder `ecommerce-purchase-mlops`. All four snapshots were pushed from the local cache, and `dvc status -c -r azure` reported the cache and remote in sync.

```powershell
python -m pip install "dvc[azure]"
dvc remote modify --local azure sas_token "<SAS token>"   # stored in the ignored .dvc/config.local
dvc pull                                                  # uses the default azure remote
```

The SAS token is never committed. GitHub Actions receives it as the `AZURE_SAS_TOKEN` secret, and the continuous-training workflow runs `dvc pull -r azure` on a clean runner before validating the release with `ml.data.load_splits`, which checks every CSV against the manifest checksums and row counts.

## Restore from DagsHub Storage (backup remote)

The named remote `dagshub` uses the built-in `s3://dvc` bucket at `https://dagshub.com/Martine117/ecommerce-purchase-mlops.s3`. It holds the same snapshots as the default Azure remote and is kept as a backup. Select it explicitly with `-r dagshub`. [DagsHub Storage setup](https://dagshub.com/docs/feature_guide/dagshub_storage/#working-with-the-dvc-remote)

Install the development dependencies from the repository root with Python 3.13. They include DVC's S3 adapter.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r ml/requirements-dev.txt
```

Use a DagsHub access token for both S3 credential fields. The following commands prompt without echoing the token and pass it only to the local process environment. Run them in a dedicated PowerShell session. The token used for MLflow can also be used here if it has repository storage access.

```powershell
$token = Read-Host "DagsHub access token" -AsSecureString
$env:AWS_ACCESS_KEY_ID = [System.Net.NetworkCredential]::new("", $token).Password
$env:AWS_SECRET_ACCESS_KEY = $env:AWS_ACCESS_KEY_ID
try {
    .venv/Scripts/python.exe -m dvc pull -r dagshub
    if ($LASTEXITCODE -ne 0) { throw "DVC pull failed" }
    .venv/Scripts/python.exe -m dvc status
} finally {
    Remove-Item Env:AWS_ACCESS_KEY_ID,Env:AWS_SECRET_ACCESS_KEY
    $token.Dispose()
}
```

To publish the prepared snapshots from a populated local cache, use `.venv/Scripts/python.exe -m dvc push -r dagshub` with the same credentials. If the local cache already has the files, `dvc checkout` restores them without a remote request.

## Rebuild from the pinned source

Build into a new directory because `data/prepared/` also contains the Git-tracked DVC pointers. Run the following on a checkout with no prepared outputs.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip" -OutFile data/raw/uci-468.zip
Expand-Archive -Path data/raw/uci-468.zip -DestinationPath data/raw -Force
.venv/Scripts/python.exe -m ml.data --output data/rebuilt
Copy-Item data/rebuilt/v1,data/rebuilt/v2,data/rebuilt/evaluation,data/rebuilt/manifest.json -Destination data/prepared -Recurse
.venv/Scripts/python.exe -m dvc commit
.venv/Scripts/python.exe -m dvc status
git diff --exit-code -- data/prepared
```

The last command should report no DVC pointer changes. See the [training and tracking commands](README_experiments.md#shared-mlflow-tracking-and-registry) for the next step. On Linux or macOS, use `.venv/bin/python` and your platform's ZIP extraction and copy commands.

## DVC snapshot identifiers

The pointers are under `data/prepared/`. DVC directory IDs ending in `.dir` cover the complete directory contents. The CSV SHA-256 values above independently verify individual split files.

| Snapshot | DVC MD5 | Git tag | Commit |
| --- | --- | --- | --- |
| V1 training | `dda9994afbe7ac53e02e89b9d61923d3.dir` | `dataset-v1` | `d6eb21d` |
| V2 training | `0bbf3b567ee0f372f77479ae08cdf7c2.dir` | `dataset-v2` | `d6eb21d` |
| Fixed validation and test | `c445e4ec1fbb27234a7076fd24835ef9.dir` | `dataset-v1`, `dataset-v2` | `d6eb21d` |
| Manifest | `109877bbd9b72d010cd777148baa7a21` | `dataset-v1`, `dataset-v2` | `d6eb21d` |

Both releases were committed together in `d6eb21d`; the DVC MD5 identifies each training snapshot. Restore a release with `git checkout dataset-v1` (or `dataset-v2`) followed by `dvc pull`.

Regenerating from the pinned UCI CSV produced byte-identical training, validation and test CSVs and manifest. DVC discovered all four pointers, relinked the data from the local cache, and reported that all data was up to date. The relinked files matched the independent rebuild.

`dvc push -r dagshub` uploaded eight cache objects. A separate checkout started with no prepared payloads and an empty dedicated DVC cache. Running `dvc pull -r dagshub` fetched all eight objects and restored the four CSVs and manifest. DVC status was clean, the Git-tracked pointers were unchanged, all four CSV SHA-256 values matched the table, and the manifest matched its DVC MD5. The same objects were then pushed to the Azure remote.

If DVC cannot write its Windows system cache, use `$env:DVC_SITE_CACHE_DIR = "$PWD/.cache/dvc-site"` before running DVC.
