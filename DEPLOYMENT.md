# Deployment and operations

Production runs one Docker image on Render, identified by its Git commit SHA and configured entirely through environment variables. GitHub Actions builds, verifies and deploys it, and runs continuous training and rollback against the shared MLflow registry on DagsHub.

## Jobs and branches

| Job | Triggered by | Checks or effects |
| --- | --- | --- |
| `ci` (`ci.yml`) | Pull requests into `dev`, `staging`, `main` | Lint, tests, Docker build, container smoke test with a local test registry |
| `validate-release-candidate` (`staging.yml`) | Push to `staging` | Container with the real champion, real prediction, version check |
| `deploy` (`deploy.yml`) | Push to `main`, manual dispatch | SHA-tagged image to GHCR, Render deploy of that image, readiness wait, live prediction and version check |
| `ct` (`ct.yml`) | Manual dispatch: `dataset_version`, `model_name`, `candidate`, `force_retrain` | Validate data, evaluate champion, retrain, gate, promote or retain, verify serving |
| `rollback` (`rollback.yml`) | Manual dispatch: `model_name`, `version` | Alias to an approved version, verify serving |

## Runtime configuration and secrets

Names only; values live in GitHub Actions secrets and variables, Render environment variables, or a local git-ignored `.env`.

| Name | Kind | Used by |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Secret | App on Render, staging, deploy, CT, rollback |
| `MODEL_NAME` | Variable / env | App; selects the registry model (default `ecommerce-purchase-predictor`) |
| `GIT_SHA` | Build argument | Baked into the image and reported by `/model-info` |
| `PORT` | Env (set by Render) | Uvicorn port, default 8000 |
| `AZURE_SAS_TOKEN` | Secret | CT, to `dvc pull` from Azure Blob Storage |
| `GHCR_TOKEN` | Secret | Deploy, to push images to `ghcr.io/walaamakke1` |
| `RENDER_DEPLOY_HOOK` | Secret | Deploy, CT and rollback, to trigger a Render deploy |
| `PROD_URL` | Variable | Live smoke tests |

Render health check path: `/ready`. Images are public on GHCR and contain no data, `.env` files or credentials (`.dockerignore`).

## Reproducing a deployment

Normal path: merge `staging` into `main`, or run **Actions → deploy → Run workflow** on `main`.

By hand:

```bash
SHA=$(git rev-parse HEAD)
docker build --build-arg GIT_SHA=$SHA -t ghcr.io/walaamakke1/ecommerce-purchase-mlops:$SHA .
docker push ghcr.io/walaamakke1/ecommerce-purchase-mlops:$SHA
curl -X POST "$RENDER_DEPLOY_HOOK&imgURL=ghcr.io%2Fwalaamakke1%2Fecommerce-purchase-mlops%3A$SHA"
curl https://ecommerce-purchase.onrender.com/model-info   # expect git_sha == $SHA
```

## Model refresh and rollback

The app resolves the `champion` alias to a concrete version only at startup, so a redeploy is the refresh. CT and rollback trigger it through the deploy hook for the production model, and verify a fresh container for the demo model.

Rollback: **Actions → rollback → Run workflow** with `model_name` and an approved `version`. Equivalent commands:

```bash
python -m ml.rollback --model-name ecommerce-purchase-predictor --version <approved version>
bash scripts/verify_production.sh <approved version>
```

`ml/rollback.py` refuses any version not tagged `approved=true`, and records the change as an MLflow run.

## If the app fails to become ready after a model change

1. The app loads the champion and runs a warm-up prediction before serving. If that fails, the process exits and `/ready` never returns 200.
2. Render health-checks `/ready` on the new deploy; a deploy that never becomes healthy is not switched in, so the previous instance keeps serving.
3. The workflow's version check times out and the job fails, which alerts the team in GitHub.
4. The registry alias may now point to a version the live app is not serving. Run `rollback.yml` with the previous champion (recorded as `champion_version_before` on the CT run), which redeploys and verifies it.

## Logs

The app writes to standard output. Render keeps the log stream (Dashboard → service → Logs); GitHub Actions keeps job logs per run. Secret values are masked in Actions logs and never logged by the app.

## The twelve factors

| Factor | How the project implements it |
| --- | --- |
| I. Codebase | One GitHub repo; staging and production are deployed from it by branch |
| II. Dependencies | Pinned in `ml/requirements.txt`, installed into the image; nothing relies on system packages |
| III. Config | All settings and credentials come from environment variables (`MLFLOW_*`, `MODEL_NAME`, `PORT`, `GIT_SHA`) |
| IV. Backing services | MLflow on DagsHub and Azure Blob Storage are attached resources addressed by URL; swapping one only changes configuration |
| V. Build, release, run | Build: image tagged with the commit SHA. Release: that image plus Render environment. Run: the container. The model version is resolved at run time from the alias |
| VI. Processes | Stateless app; the model is fetched from the registry at startup, nothing is written to local disk |
| VII. Port binding | Self-contained Uvicorn server bound to `$PORT` |
| VIII. Concurrency | Scales by running more identical containers; limited relevance on the single free Render instance |
| IX. Disposability | Fast start, readiness only after the model works, safe to stop and replace at any time |
| X. Dev/prod parity | The same Dockerfile runs in CI, staging, CT verification and production |
| XI. Logs | Written to stdout as an event stream and collected by Render and GitHub Actions |
| XII. Admin processes | CT, rollback and the controlled test run as one-off commands (`python -m ml.ct`, `ml.rollback`, `ml.controlled_degrade`) from the same codebase |
## Monitoring

Local stack: `docker compose up -d` starts the API (demo model, fault injection enabled), Prometheus (scrapes `/metrics` every 5 s) and Grafana (http://localhost:3000, dashboard `monitoring/dashboard.json`).

- **Logs:** one JSON object per line on stdout (structlog), level from `LOG_LEVEL`. Startup logs the loaded model version; every request logs method, path, status and duration; every prediction logs model version, prediction, score, latency, feature count and missing values. Each line carries the request's `X-Request-ID`, which is also returned in the response. Input rows and credentials are never logged. Docker keeps at most 3 log files of 10 MB.
- **Metrics:** `http_requests_total`, `http_request_duration_seconds`, `predictions_total`, `model_info`, `feature_drift`.
- **Drift:** every 100 predictions, total variation distance per feature between the last 500 inputs and the champion's `training-profile.json` (from its `approval_run_id` run), so drift follows a rollback. Threshold 0.20 (`ml/drift.py`). The drifted file `data/drift/v3_evaluation.csv` (`python -m ml.make_v3`, tracked by DVC) raised Month to 0.37 and TrafficType to 0.26; normal traffic stays below 0.06.
- **Alerts (email):** API down (`up{job="api"} < 1` for 1 min), high error rate (5xx share of `/predict` above 5% for 2 min), data drift (`max(feature_drift)` at or above 0.20 for 2 min; investigate, do not retrain automatically). Each was triggered and resolved: `docker compose stop api`, `scripts/replay.py --broken`, and the v3 drift replay.
- **Fault injection** (`ENABLE_FAULT_INJECTION=true` plus header `X-Fail: 1`) exists only in the local compose stack, never on Render.
- **Rollback watch:** rolling the demo champion from version 3 to 1 and back is visible in the "Model version served" panel and in the `model_loaded` and `prediction_made` logs.
- **Production:** the live Render app emits the same JSON logs (Render log stream) and serves `/metrics`; the production model's drift reference was added with `python -m ml.backfill_profile`.
