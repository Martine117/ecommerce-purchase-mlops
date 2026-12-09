"""Registers a tiny champion model in a local test MLflow server, for CI only.

    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/make_ci_registry.py [model-name]
Prints the champion version on the last line.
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

name = sys.argv[1] if len(sys.argv) > 1 else "ecommerce-purchase-predictor"
uri = os.environ["MLFLOW_TRACKING_URI"]
mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)
mlflow.set_experiment("ci-smoke")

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

with mlflow.start_run():
    mlflow.sklearn.log_model(model, "model", registered_model_name=name)
    profile = {col: X[col].astype(str).value_counts(normalize=True).round(6).to_dict() for col in X.columns}
    mlflow.log_dict(profile, "training-profile.json")

client = MlflowClient()
version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
client.set_registered_model_alias(name, "champion", str(version))
print(version)