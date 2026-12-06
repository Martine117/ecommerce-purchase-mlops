import os
from contextlib import asynccontextmanager

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request
from mlflow import MlflowClient
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ml.tracking import configure_tracking

from pathlib import Path

from fastapi.responses import FileResponse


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
    yield

app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(session: SessionInput, request: Request):
    row = pd.DataFrame([session.model_dump()])
    model = request.app.state.model

    return {
        "purchase": bool(model.predict(row)[0]),
        "probability": float(model.predict_proba(row)[0, 1]),
        "model_version": request.app.state.model_version,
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
    
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))