"""Prints the version the champion alias points to (uses MLFLOW_* env vars)."""
import os
import sys

from mlflow import MlflowClient

name = sys.argv[1] if len(sys.argv) > 1 else os.getenv("MODEL_NAME", "ecommerce-purchase-predictor")
print(MlflowClient().get_model_version_by_alias(name, "champion").version)