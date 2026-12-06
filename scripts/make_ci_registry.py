"""Builds a throwaway local MLflow registry with a tiny champion model.

Used only by CI to start the real container without DagsHub:
    python scripts/make_ci_registry.py /tmp/ci-registry [model-name]
"""
import os
import sys

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

root = os.path.abspath(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else "ecommerce-purchase-predictor"
os.makedirs(root, exist_ok=True)
uri = f"sqlite:///{root}/mlflow.db"
mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)

rng = np.random.default_rng(0)
n = 200
X = pd.DataFrame({
    "Month": rng.choice(["Feb", "Mar", "May", "Nov", "Dec"], n),
    "OperatingSystems": rng.integers(1, 9, n),
    "Browser": rng.choice([1, 2, 3, 4, 5], n),
    "Region": rng.integers(1, 10, n),
    "TrafficType": rng.integers(1, 21, n),
    "VisitorType": rng.choice(["New_Visitor", "Returning_Visitor", "Other"], n),
    "Weekend": rng.choice([True, False], n),
})
y = rng.integers(0, 2, n).astype(bool)
model = Pipeline([
    ("prep", ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), list(X.columns))])),
    ("clf", LogisticRegression(max_iter=200)),
]).fit(X, y)

client = MlflowClient()
experiment_id = client.create_experiment("ci-smoke", artifact_location=f"file://{root}/artifacts")
with mlflow.start_run(experiment_id=experiment_id):
    mlflow.sklearn.log_model(model, "model", registered_model_name=name)
version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
client.set_registered_model_alias(name, "champion", str(version))
print(version)