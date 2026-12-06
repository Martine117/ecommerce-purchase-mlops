# Purchase Prediction App

The FastAPI app estimates whether an e-commerce session will end in a purchase.
At startup it resolves the MLflow `champion` alias to a specific model version,
loads that version, and makes a sample prediction before reporting readiness.

## Run with Docker

From the repository root, set these environment variables in PowerShell:

- `MLFLOW_TRACKING_URI`
- `MLFLOW_TRACKING_USERNAME`
- `MLFLOW_TRACKING_PASSWORD`

See `ml/INTEGRATION.md` for the DagsHub configuration. Keep credentials out of Git.

```powershell
docker build -t ecommerce-purchase-app .
docker run --rm -p 8001:8000 `
  --env MLFLOW_TRACKING_URI `
  --env MLFLOW_TRACKING_USERNAME `
  --env MLFLOW_TRACKING_PASSWORD `
  ecommerce-purchase-app
```

## Verify the app

1. Open http://127.0.0.1:8001/ready. Expect HTTP 200 with `ready: true` and `model_version`.
2. Open http://127.0.0.1:8001/ and click **Predict purchase** with the prefilled sample.
3. Confirm the prediction includes an estimated probability and the same model
   version as `/ready`.

To test the API directly, open http://127.0.0.1:8001/docs and try `POST /predict`
with this request:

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

The response includes `purchase`, `probability` (between 0 and 1), and
`model_version`. Change `Browser` to `9` to verify that invalid input returns
HTTP 422.

## Run the automated API tests

From the repository root, using Python 3.13:

```powershell
python -m pip install -r ml/requirements.txt "cloudpickle==3.1.3" pytest httpx
python -m pytest tests/test_app.py -v
```

The tests use a fake model and a simulated registry, so they can run without
DagsHub credentials.