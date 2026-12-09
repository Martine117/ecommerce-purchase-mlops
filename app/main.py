import json
import logging
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import mlflow.artifacts
import mlflow.sklearn
import pandas as pd
import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from mlflow import MlflowClient
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator
from structlog.contextvars import bind_contextvars, clear_contextvars

from ml.drift import compare_distributions
from ml.tracking import configure_tracking

# ---------- Structured JSON logging: one JSON object per line on stdout ----------
LOG_LEVEL = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(LOG_LEVEL),
)
log = structlog.get_logger()

# ---------- Prometheus metrics ----------
REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "HTTP request duration", ["path"])
PREDICTIONS = Counter("predictions_total", "Predictions served", ["prediction", "model_version"])
MODEL_INFO = Gauge("model_info", "Model version being served (always 1)", ["model_version"])
DRIFT = Gauge("feature_drift", "Drift of each feature over the last 500 predictions", ["feature"])
DRIFT_WINDOW = 500
DRIFT_EVERY = 100


class SessionInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    Month: Literal[
        "Jan", "Feb", "Mar", "Apr", "May", "June",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    OperatingSystems: Annotated[int, Field(ge=1, le=8)]
    Browser: Annotated[int, Field(ge=1, le=13)]
    Region: Annotated[int, Field(ge=1, le=9)]
    TrafficType: Annotated[int, Field(ge=1, le=20)]
    VisitorType: Literal["New_Visitor", "Returning_Visitor", "Other"]
    Weekend: bool

    @field_validator("Browser")
    @classmethod
    def validate_browser(cls, value: int) -> int:
        if value == 9:
            raise ValueError("Browser code 9 is outside the supported input vocabulary")
        return value


FEATURES = list(SessionInput.model_fields)


def load_drift_reference(champion):
    """The training profile of the run that approved the champion, so drift follows rollbacks."""
    tags = getattr(champion, "tags", None) or {}
    run_id = tags.get("approval_run_id") or getattr(champion, "run_id", None)
    if not run_id:
        return None
    try:
        available = {item.path for item in MlflowClient().list_artifacts(run_id)}
        if "training-profile.json" not in available:
            log.warning("drift_reference_missing", run_id=run_id, error="no training-profile.json")
            return None
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="training-profile.json")
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - drift is optional; the app must still serve
        log.warning("drift_reference_missing", run_id=run_id, error=type(error).__name__)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_tracking()

    name = os.getenv("MODEL_NAME", "ecommerce-purchase-predictor")
    champion = MlflowClient().get_model_version_by_alias(name, "champion")
    version = str(champion.version)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")

    startup_sample = SessionInput(
        Month="May",
        OperatingSystems=3,
        Browser=2,
        Region=1,
        TrafficType=1,
        VisitorType="Returning_Visitor",
        Weekend=True,
    )
    model.predict_proba(pd.DataFrame([startup_sample.model_dump()]))

    app.state.model = model
    app.state.model_name = name
    app.state.model_version = version
    app.state.drift_reference = load_drift_reference(champion)
    app.state.drift_window = deque(maxlen=DRIFT_WINDOW)
    app.state.drift_seen = 0
    MODEL_INFO.labels(model_version=version).set(1)
    log.info("model_loaded", model_name=name, model_version=version,
             drift_reference=app.state.drift_reference is not None)
    yield

app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next):
    clear_contextvars()
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    bind_contextvars(request_id=request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:  # noqa: BLE001 - any crash must become a logged 500
        log.error("request_failed", method=request.method, path=request.url.path, error=type(error).__name__)
        response = JSONResponse({"detail": "Internal Server Error"}, status_code=500)
    seconds = time.perf_counter() - start
    path = request.url.path
    REQUESTS.labels(method=request.method, path=path, status=str(response.status_code)).inc()
    LATENCY.labels(path=path).observe(seconds)
    if path != "/metrics":
        fields = {"method": request.method, "path": path, "status": response.status_code,
                  "duration_ms": round(seconds * 1000, 1)}
        if response.status_code >= 500:
            log.error("request", **fields)
        else:
            log.info("request", **fields)
    response.headers["X-Request-ID"] = request_id
    return response


def record_drift(app, row):
    reference = app.state.drift_reference
    if reference is None:
        return
    app.state.drift_window.append(row)
    app.state.drift_seen += 1
    if app.state.drift_seen % DRIFT_EVERY == 0:
        recent = pd.DataFrame(list(app.state.drift_window))
        for feature in FEATURES:
            DRIFT.labels(feature=feature).set(compare_distributions(recent[feature], reference.get(feature, {})))


@app.post("/predict")
def predict(session: SessionInput, request: Request):
    if os.getenv("ENABLE_FAULT_INJECTION") == "true" and request.headers.get("X-Fail") == "1":
        raise RuntimeError("Injected fault for alert testing")
    start = time.perf_counter()
    values = session.model_dump()
    row = pd.DataFrame([values])
    model = request.app.state.model
    version = request.app.state.model_version

    purchase = bool(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])

    label = str(int(purchase))
    PREDICTIONS.labels(prediction=label, model_version=version).inc()
    log.info("prediction_made", model_version=version, prediction=label, score=round(probability, 4),
             latency_ms=round((time.perf_counter() - start) * 1000, 1),
             n_features=row.shape[1], n_missing=int(row.isna().sum().sum()))
    record_drift(request.app, values)

    return {
        "purchase": purchase,
        "probability": probability,
        "model_version": version,
    }

@app.get("/ready")
def ready(request: Request):
    return {
        "ready": True,
        "model_version": request.app.state.model_version,
    }

@app.get("/model-info")
def model_info(request: Request):
    return {
        "model_name": request.app.state.model_name,
        "model_version": request.app.state.model_version,
        "git_sha": os.getenv("GIT_SHA", "unknown"),
    }

@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))
