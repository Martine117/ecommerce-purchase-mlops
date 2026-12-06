# E-Commerce Purchase Prediction

A final-year MLOps project that predicts, at the start of an online shopping session, whether the session ends in a purchase. The binary target is `Revenue` in the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

**Live app:** https://ecommerce-purchase.onrender.com  
The free Render instance sleeps when idle; the first request can take up to a minute.

## Using the app

Open the URL, choose the seven session details and press **Predict purchase**. The page shows the prediction, the estimated purchase probability and the model version that answered.

| Endpoint | Method | Returns |
| --- | --- | --- |
| `/` | GET | Web form |
| `/predict` | POST | `{"purchase": bool, "probability": float, "model_version": "1"}` |
| `/model-info` | GET | Loaded model name, concrete registry version and image commit SHA |
| `/ready` | GET | 200 only after the champion model is loaded and a warm-up prediction succeeded |

### Sample inputs

```bash
curl -X POST https://ecommerce-purchase.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Month":"May","OperatingSystems":3,"Browser":2,"Region":1,"TrafficType":1,"VisitorType":"Returning_Visitor","Weekend":true}'

curl -X POST https://ecommerce-purchase.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Month":"Nov","OperatingSystems":2,"Browser":2,"Region":1,"TrafficType":2,"VisitorType":"New_Visitor","Weekend":false}'
```

Invalid input is rejected with HTTP 422, for example an unknown month, a browser code outside the trained vocabulary (`Browser: 9`), a wrong type or a missing field.

## Architecture

```
Browser → Render (Docker image ghcr.io/walaamakke1/ecommerce-purchase-mlops:<commit SHA>)
        → FastAPI app resolves the MLflow "champion" alias → loads that concrete version
MLflow Tracking + Model Registry: DagsHub      Data snapshots: DVC → Azure Blob Storage (wut2026/dvc)
GitHub Actions: CI on pull requests · staging validation · production deploy · continuous training · rollback
```

## Team responsibilities

| Member | Owns | Team handoff |
| --- | --- | --- |
| 1 · ML and data | `ml/` · DVC snapshots, split design, preprocessing, training, experiment tracking and promotion criteria | Feature schema, evaluation gates and model registry contract |
| 2 · Application | `app/` and application tests in `tests/` · inference, input validation, readiness and loaded model version | Sample inputs and the prediction and readiness interfaces |
| 3 · DevOps | `.github/workflows/`, `scripts/`, container packaging, `DEPLOYMENT.md` · CI/CD, hosting, continuous training and rollback | ML commands and app interfaces wired into verified workflows |

Each member owns tests for their component. Teammates review changes that affect shared interfaces.

## Branch and review flow

Open a reviewed pull request from a short-lived `feature/*` branch into `dev`. Promote integrated changes from `dev` into `staging` and then from `staging` into `main`, using reviewed pull requests at each step. Use merge commits to preserve the shared branch ancestry.

| Branch | Purpose |
| --- | --- |
| `main` | Production releases; every push deploys |
| `staging` | Release candidate validation |
| `dev` | Team integration |
| `feature/*` | Short-lived work branches from `dev` (for example `feature/ml-pipeline`, `feature/web-app`, `feature/ci-cd`, `feature/ct`) |

`dev`, `staging` and `main` are protected: changes arrive only through pull requests, one approval is required, and the `ci` check must pass before merging.

## Workflows and triggers

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | Pull request targeting `dev`, `staging` or `main` | Ruff lint, full pytest suite, Docker build, then starts the built image against a local test MLflow registry and smoke-tests `/ready`, `/model-info`, a real prediction and a rejected invalid input |
| `staging.yml` | Push to `staging` | Builds the release candidate, starts it with the real DagsHub champion, runs a real prediction and checks the expected model version |
| `deploy.yml` | Push to `main`, or manual dispatch | Builds and pushes an image tagged with the commit SHA, deploys exactly that image to Render, waits for readiness and the new commit, then smoke-tests a live prediction and the expected model version |
| `ct.yml` (continuous-training) | Manual dispatch with a dataset version input | Fetches the DVC snapshot from Azure, validates it, scores the champion, retrains when the rule triggers, applies the fixed gates, promotes or retains, and verifies serving |
| `rollback.yml` | Manual dispatch with a version input | Moves the champion alias to an earlier approved version, then verifies serving with a real prediction |

## Continuous training

- **Primary metric:** ROC-AUC on the held-out test split, higher is better. The threshold is tuned on the validation split only; neither model sees the test split during fitting or tuning.
- **Retraining rule:** retrain when there is no champion, when the selected dataset version differs from the champion's, or when the champion scores below the quality floor.
- **Gates (fixed before evaluation):** candidate ROC-AUC ≥ 0.65 and, when a champion exists, ≥ champion + 0.01 on the same rows.

Demonstration on the separate registry model `ecommerce-purchase-demo` (production is untouched):

| Run | Result |
| --- | --- |
| CT, v1 | No champion: baseline 0.6590 promoted as version 1 |
| CT, v2 | Retrained; 0.6592 is only +0.0002 over the champion, so version 1 was retained |
| Controlled test | `ml/controlled_degrade.py` registered a deliberately degraded champion (version 2, ROC-AUC 0.5269, tagged `approved=false`, `controlled_test=true`) |
| CT, v2 | Detected the drop below the floor, retrained and promoted version 3 (+0.1323) |
| Rollback | Champion moved to version 1, then back to version 3, each verified in a fresh container; rollback to the unapproved version 2 is refused |

On real data the v2 candidates never beat the v1 champion by the fixed +0.01, so promotion is shown with a clearly labelled controlled test, as the assignment allows.

## Repository layout

| Path | Contents |
| --- | --- |
| `app/` | FastAPI app and web form |
| `ml/` | Data preparation, training, tracking, promotion, CT and rollback |
| `tests/` | Application, ML and promotion-gate tests |
| `scripts/` | CI test registry and serving verification helpers |
| `data/prepared/*.dvc` | DVC pointers to the dataset snapshots |
| `.github/workflows/` | CI, staging, deploy, CT and rollback workflows |

## Further documentation

- [DEPLOYMENT.md](DEPLOYMENT.md): jobs, secrets, reproducing a deployment, rollback, failure handling and the twelve factors
- [ml/README_data.md](ml/README_data.md): data source, licence, splits and snapshot hashes
- [ml/README_experiments.md](ml/README_experiments.md): metrics, quality gates and model selection evidence
- [app/README.md](app/README.md): application details