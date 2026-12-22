"""REST API. Run from the project root: uvicorn src.api:app"""
import os
import secrets
import time
from datetime import datetime
from enum import Enum

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from src.anomaly_detection import WEEK
from src.forecasting import MODELS
from src.service import ModelStore

app = FastAPI(title="Load Forecasting Service",
              description="Hourly electricity load: forecasts and anomaly detection.", version="1.0")
_store = ModelStore()
ModelName = Enum("ModelName", {name: name for name in MODELS}, type=str)
TrainableName = Enum("TrainableName", {name: name for name in [*MODELS, "detector"]}, type=str)


def get_store() -> ModelStore:
    return _store


class Reading(BaseModel):
    timestamp: datetime
    load_MW: float = Field(gt=0, allow_inf_nan=False)


class Readings(BaseModel):
    readings: list[Reading] = Field(min_length=WEEK + 1, max_length=WEEK * 53)


def require_key(x_api_key: str = Header(default="")):
    expected = os.environ.get("RETRAIN_API_KEY", "")
    if not expected:
        raise HTTPException(403, "retraining is disabled: set RETRAIN_API_KEY on the server")
    if not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "wrong or missing X-API-Key header")


# Plain `def` endpoints: FastAPI runs them in a thread pool, so a slow fit does not block others.
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast")
def forecast(model: ModelName = ModelName.xgboost, horizon: int = Query(24, ge=1, le=720),
             store: ModelStore = Depends(get_store)):
    """Forecast `horizon` hours after the end of the data, with a 90% interval."""
    pred = store.get(model.value).predict(horizon).round(1)
    return {"model": model.value, "horizon": horizon,
            "forecast": [{"timestamp": t.isoformat(), **row}
                         for t, row in zip(pred.index, pred.to_dict("records"))]}


@app.post("/detect_anomalies")
def detect_anomalies(body: Readings, store: ModelStore = Depends(get_store)):
    """Find unusual hours in consecutive hourly readings. The first 168 are context only."""
    index = pd.DatetimeIndex([r.timestamp.replace(tzinfo=None) for r in body.readings])
    if not (np.diff(index.values) == np.timedelta64(1, "h")).all():
        raise HTTPException(422, "readings must be consecutive hours, oldest first, with no gaps")
    detector = store.get("detector")
    found = detector.detect(pd.Series([r.load_MW for r in body.readings], index=index))
    hits = found[found["is_anomaly"]].round(2)
    return {"hours_checked": len(found), "threshold": round(detector.threshold, 2),
            "anomalies": [{"timestamp": t.isoformat(), "load_MW": r.load_MW, "score": r.anomaly_score}
                          for t, r in zip(hits.index, hits.itertuples())]}


@app.post("/retrain", dependencies=[Depends(require_key)])
def retrain(model: TrainableName = TrainableName.xgboost, store: ModelStore = Depends(get_store)):
    """Refit on the current data file and swap the new model in. Returns when it is live."""
    start = time.perf_counter()
    if store.retrain(model.value) is None:
        raise HTTPException(409, f"{model.value} is already being retrained")
    return {"model": model.value, "status": "retrained", "seconds": round(time.perf_counter() - start, 1)}
