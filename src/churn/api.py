"""FastAPI service that serves the saved churn pipeline.

    uvicorn churn.api:app --port 8000      (docs at http://localhost:8000/docs)

Endpoints
  GET  /health          model version, model type, decision threshold
  POST /predict         one customer  -> churn probability, at_risk flag, top 3 reasons
  POST /predict/batch   up to 1,000 customers
  GET  /stats           simple monitoring: request count, latency, average predicted risk,
                        and input drift compared with the training data
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression

from .data import FEATURES, NUMERIC_COLS

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
MAX_BATCH = 1000
DRIFT_MIN_ROWS = 30          # do not report drift on a handful of requests
DRIFT_ALERT_STD = 0.5        # mean moved by more than half a training std -> flag it

log = logging.getLogger("churn.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

class Customer(BaseModel):
    """One customer's features as of month end. Bad input gets a clear 422."""
    city: Literal["bengaluru", "bhubaneswar", "chennai", "hyderabad", "kolkata", "pune"]
    connection_type: Literal["cable", "fiber"]
    router_type: Literal["dual_band", "single_band", "wifi6"]
    acquisition_channel: Literal["field_sales", "online", "partner", "referral"]
    last_pay_method: Literal["card", "cash", "netbanking", "unknown", "upi"]
    tenure_months: float = Field(ge=0)
    plan_speed_mbps: float = Field(ge=0)
    plan_months: float = Field(ge=0)
    price: float = Field(ge=0)
    discount: float = Field(ge=0)
    price_per_month: float = Field(ge=0)
    gb_1m: float = Field(ge=0)
    gb_3m: float = Field(ge=0)
    gb_trend: float | None = Field(default=None, ge=0)
    active_days_1m: float = Field(ge=0)
    active_days_trend: float | None = Field(default=None, ge=0)
    speed_ratio_3m: float | None = Field(default=None, ge=0)
    speed_missing_3m: float = Field(ge=0)
    restarts_3m: float = Field(ge=0)
    devices_max_3m: float = Field(ge=0)
    tickets_30d: float = Field(ge=0)
    tickets_90d: float = Field(ge=0)
    reopened_90d: float = Field(ge=0)
    open_tickets: float = Field(ge=0)
    service_tickets_90d: float = Field(ge=0)
    avg_fix_hours_90d: float | None = Field(default=None, ge=0)
    outage_hrs_30d: float = Field(ge=0)
    outage_hrs_60d: float = Field(ge=0)
    outage_count_60d: float = Field(ge=0)
    avg_days_late: float | None = Field(default=None, ge=0)
    max_days_late: float | None = Field(default=None, ge=0)

    model_config = {"json_schema_extra": {"example": {"city": "pune", "connection_type": "fiber", "router_type": "single_band", "acquisition_channel": "field_sales", "last_pay_method": "upi", "tenure_months": 7, "plan_speed_mbps": 100, "plan_months": 1, "price": 799, "discount": 0, "price_per_month": 799, "gb_1m": 60, "gb_3m": 120, "gb_trend": 0.5, "active_days_1m": 18, "active_days_trend": 0.75, "speed_ratio_3m": 0.55, "speed_missing_3m": 0, "restarts_3m": 9, "devices_max_3m": 5, "tickets_30d": 2, "tickets_90d": 3, "reopened_90d": 1, "open_tickets": 1, "service_tickets_90d": 3, "avg_fix_hours_90d": 60, "outage_hrs_30d": 14, "outage_hrs_60d": 25, "outage_count_60d": 7, "avg_days_late": 6, "max_days_late": 15}}}


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    churn_probability: float
    at_risk: bool
    threshold: float            # risk above which an offer pays for itself
    top_reasons: list[str]


# --------------------------------------------------------------------------- model loading
class ModelBundle:
    def __init__(self, model_dir: Path):
        self.pipeline = joblib.load(model_dir / "churn_pipeline.joblib")
        self.card = json.loads((model_dir / "model_card.json").read_text())
        self.assumptions = self.card["assumptions"]
        self.ref = self.card["reference_stats"]["numeric"]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[FEATURES])[:, 1]

    def thresholds(self, df: pd.DataFrame) -> np.ndarray:
        """Contact only if risk x saving is more than the offer cost, so the cut-off depends on price."""
        a = self.assumptions
        value = a["save_rate"] * a["months_saved"] * df["price_per_month"].to_numpy(float)
        return a["offer_cost"] / np.maximum(value, 1e-9)

    def reasons(self, df: pd.DataFrame, k: int = 3) -> list[list[str]]:
        """Top input columns pushing each customer's risk up (exact for both model types)."""
        model = self.pipeline.named_steps["model"]
        prep = self.pipeline.named_steps["prep"]
        Z = prep.transform(df[FEATURES])
        names = prep.get_feature_names_out()
        if isinstance(model, LogisticRegression):
            contrib = Z * model.coef_[0]
        else:
            contrib = model.booster_.predict(Z, pred_contrib=True)[:, :-1]
        cols = []
        for name in names:
            raw = name.split("__", 1)[1].replace("missingindicator_", "")
            cols.append(next(c for c in sorted(FEATURES, key=len, reverse=True)
                             if raw == c or raw.startswith(c + "_")))
        out = []
        for i, row in enumerate(contrib):
            by_col: dict[str, float] = {}
            for col, value in zip(cols, row):
                by_col[col] = by_col.get(col, 0.0) + float(value)
            top = sorted(((v, c) for c, v in by_col.items() if v > 0), reverse=True)[:k]
            out.append([f"{c} = {df.iloc[i][c]}" for _, c in top])
        return out


bundle: ModelBundle | None = None
latencies_ms: deque[float] = deque(maxlen=1000)
recent_inputs: deque[dict] = deque(maxlen=5000)
recent_probs: deque[float] = deque(maxlen=5000)
started = datetime.now(timezone.utc)

def load_model() -> None:
    global bundle
    try:
        bundle = ModelBundle(MODEL_DIR)
        log.info("Loaded %s", bundle.card["chosen_model"])
    except FileNotFoundError:
        bundle = None
        log.error("No model in %s - run `python -m churn.train` first", MODEL_DIR)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Customer churn API", version="3.0.0", lifespan=lifespan)


def _require_model() -> ModelBundle:
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Train it with `python -m churn.train`.")
    return bundle


def _log_predictions(rows: list[dict], probs: np.ndarray, ms: float) -> None:
    latencies_ms.append(ms)
    recent_inputs.extend(rows)
    recent_probs.extend(float(p) for p in probs)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a") as f:
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for row, p in zip(rows, probs):
                f.write(json.dumps({"ts": ts, "prob": round(float(p), 4), **row}) + "\n")
    except OSError as exc:          # logging must never break a prediction
        log.warning("Could not write prediction log: %s", exc)


def _score(customers: list[Customer]) -> list[Prediction]:
    b = _require_model()
    rows = [c.model_dump() for c in customers]
    t0 = time.perf_counter()
    df = pd.DataFrame(rows)
    df[NUMERIC_COLS] = df[NUMERIC_COLS].astype(float)
    try:
        probs = b.predict(df)
        reasons = b.reasons(df)
    except Exception as exc:  # noqa: BLE001 - return a clean error, keep details in the log
        log.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed") from exc
    _log_predictions(rows, probs, (time.perf_counter() - t0) * 1000)
    return [Prediction(churn_probability=round(float(p), 4), at_risk=bool(p > t),
                       threshold=round(float(t), 4), top_reasons=r)
            for p, t, r in zip(probs, b.thresholds(df), reasons)]


@app.get("/health")
def health() -> dict:
    b = _require_model()
    return {"status": "ok", "model": b.card["chosen_model"],
            "model_version": b.card["model_version"], "assumptions": b.assumptions,
            "trained_utc": b.card["created_utc"], "data_sha256": b.card["train_sha256"][:12]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch) -> list[Prediction]:
    return _score(batch.customers)


@app.get("/stats")
def stats() -> dict:
    b = _require_model()
    n = len(recent_probs)
    out = {"since_utc": started.isoformat(timespec="seconds"), "predictions": n,
           "requests": len(latencies_ms)}
    if latencies_ms:
        lat = np.array(latencies_ms)
        out["latency_ms"] = {"p50": round(float(np.percentile(lat, 50)), 2),
                             "p95": round(float(np.percentile(lat, 95)), 2)}
    if n:
        out["mean_predicted_risk"] = round(float(np.mean(recent_probs)), 4)
        out["training_churn_rate"] = b.card["reference_stats"]["churn_rate"]
    if n >= DRIFT_MIN_ROWS:
        live = pd.DataFrame(list(recent_inputs))
        drift = {}
        for col in NUMERIC_COLS:
            shift = (live[col].mean() - b.ref[col]["mean"]) / b.ref[col]["std"]
            drift[col] = {"live_mean": round(float(live[col].mean()), 2),
                          "train_mean": b.ref[col]["mean"],
                          "shift_in_std": round(float(shift), 3),
                          "alert": bool(abs(shift) > DRIFT_ALERT_STD)}
        out["numeric_drift"] = drift
    else:
        out["numeric_drift"] = f"needs at least {DRIFT_MIN_ROWS} predictions"
    return out
