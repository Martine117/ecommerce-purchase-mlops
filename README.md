# E-Commerce Purchase Prediction

A final-year MLOps project that uses session-level data to predict whether an online shopping session ends in a purchase. The binary target is `Revenue` in the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

## Goals and planned stack

- Train and evaluate a Python classification baseline and a candidate on the same held-out split.
- Version two reproducible data snapshots with DVC and Azure Blob Storage. Track experiments and approved model versions in a shared MLflow Tracking server and Model Registry.
- Serve predictions through a Dockerized Python web app. Resolve the MLflow `champion` alias to a concrete model version, expose the loaded version, and report readiness after the model can serve.
- Use pytest and GitHub Actions for validation, staged releases, deployment, and controlled retraining. Demonstrate champion promotion, retention, and rollback.

## Team responsibilities

| Member | Owns | Team handoff |
| --- | --- | --- |
| 1 · ML and data | `ml/` · DVC snapshots, split design, preprocessing, training, experiment tracking, and promotion criteria | Publish the feature schema, evaluation gates, and model registry contract. |
| 2 · Application | `app/` and application tests in `tests/` · inference, input validation, readiness, and loaded model version | Provide sample inputs and the prediction and readiness interfaces for smoke tests. |
| 3 · DevOps | `.github/workflows/`, container packaging, and deployment documentation in `docs/` · CI/CD, retraining orchestration, and runtime configuration | Wire the ML commands and app interfaces into workflows and verify releases. |

Each member owns tests for their component. Teammates review changes that affect shared interfaces.

## Branch and review flow

Open a reviewed pull request from a short-lived `feature/*` branch into `dev`. Promote integrated changes from `dev` into `staging` and then from `staging` into `main`, using reviewed pull requests at each step. For promotions, use merge commits to preserve the shared branch ancestry.

| Branch | Purpose |
| --- | --- |
| `main` | Production releases |
| `staging` | Release candidate validation |
| `dev` | Team integration |
| `feature/ml-pipeline` | Member 1's ML work, based on `dev` |

## Planned workflow triggers

| Trigger | Expected result |
| --- | --- |
| Pull request targeting `dev`, `staging`, or `main` | Run tests, lint or static analysis, a Docker build, and a container smoke test with a test model. |
| Merge to `staging` | Validate the release candidate in staging. |
| Merge to `main` | Deploy the verified image, wait for readiness, and smoke-test a live prediction and the loaded model version. |
| Manual dispatch with a dataset version | Validate the DVC snapshot, evaluate the champion and retrain when triggered, then promote and verify a passing candidate. |

Once the pull request workflow has reported its real checks, enable **Require status checks to pass before merging** for `dev`, `staging`, and `main`. Select the checks for tests, lint or static analysis, Docker build, and container smoke testing using their reported names. Verify in GitHub that the rules apply to all three branches.
