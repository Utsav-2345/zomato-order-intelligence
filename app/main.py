import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from threadpoolctl import threadpool_limits

from app.retrieval import PolicyIndex, SEARCH_METHODS
from app.support import CONFIG_PATH, SupportAssistant
from mlops.monitoring import PredictionMonitor
from src.features import CATEGORICAL, NUMERIC, RAW_FEATURES, restaurants
from src.paths import MODELS
from src.reporting import sha256

ETA_FILE = MODELS / "eta_pipeline.joblib"
CANCEL_FILE = MODELS / "cancel_pipeline.joblib"
CUTOFF_FILE = MODELS / "cancel_threshold.json"
TRACKED = {"/predict/eta": "eta", "/predict/cancel-risk": "cancel", "/support/ask": "support"}


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def local_time(cls, timestamp):
        if timestamp.tzinfo is not None:
            raise ValueError("Use a local order timestamp without a timezone offset")
        return timestamp


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1200)


@asynccontextmanager
async def lifespan(application):
    with threadpool_limits(limits=2):
        application.state.eta = joblib.load(ETA_FILE)
        application.state.cancel = joblib.load(CANCEL_FILE)
        application.state.threshold = json.loads(CUTOFF_FILE.read_text(encoding="utf-8"))["threshold"]
        application.state.versions = {
            "eta": sha256(ETA_FILE)[:12], "cancel": sha256(CANCEL_FILE)[:12], "support": "policy-stub-1",
        }
        restaurants()
        try:
            index = PolicyIndex()
        except FileNotFoundError:
            index = None
        defaults = {"method": SEARCH_METHODS[0], "threshold": .25}
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else defaults
        application.state.support = SupportAssistant(index, **config)
        application.state.monitor = PredictionMonitor()
        yield


app = FastAPI(title="Order Intelligence", lifespan=lifespan)


@app.middleware("http")
async def prediction_log(request: Request, call_next):
    name = TRACKED.get(request.url.path)
    if request.method != "POST" or name is None:
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        monitor = request.app.state.monitor
        version = request.app.state.versions[name]
        prediction, confidence = getattr(request.state, "observation", (None, None))
        try:
            monitor.record(request.url.path, version, prediction, confidence, (perf_counter()-start)*1000, status)
        except OSError:
            logging.getLogger(__name__).error("Could not write prediction log", exc_info=False)


@app.get("/")
def welcome():
    return {"message": "Welcome to the Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    state = request.app.state
    return {
        "eta": {"model": type(state.eta["model"]).__name__, "version": state.versions["eta"],
                "features": RAW_FEATURES, "engineered_features": NUMERIC + CATEGORICAL},
        "cancel_risk": {"model": type(state.cancel["model"]).__name__, "version": state.versions["cancel"],
                        "features": RAW_FEATURES, "engineered_features": NUMERIC + CATEGORICAL},
        "support": {"model": "deterministic extractive stub", "version": state.versions["support"],
                    "features": ["question"], "retrieval": state.support.method},
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    state = request.app.state
    value = float(state.eta.predict(pd.DataFrame([order.model_dump(mode="json")]))[0])
    validation_rmse = state.eta.validation_rmse_
    confidence = max(0., 1 - validation_rmse / max(value, 1.))
    request.state.observation = value, confidence
    return {"eta_minutes": value, "model_version": state.versions["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest, request: Request):
    state = request.app.state
    probability = float(state.cancel.predict_proba(pd.DataFrame([order.model_dump(mode="json")]))[0, 1])
    flag = probability >= state.threshold
    request.state.observation = {"probability": probability, "flag": flag}, probability if flag else 1 - probability
    return {"cancel_probability": probability, "flag": flag, "threshold": state.threshold,
            "model_version": state.versions["cancel"]}


@app.post("/support/ask")
def ask(message: SupportRequest, request: Request):
    reply = request.app.state.support.answer(message.question)
    request.state.observation = {"refused": reply["refused"]}, None
    return reply
