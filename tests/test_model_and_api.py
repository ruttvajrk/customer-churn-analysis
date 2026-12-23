"""Tests for the saved pipeline and the API.

Run `python -m churn.train` first (CI runs a quick training into a temp folder, see ci.yml).
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "churn_pipeline.joblib").exists(),
                                reason="train the model first")

HIGH_RISK = {
    "city": "pune", "connection_type": "fiber", "router_type": "single_band",
    "acquisition_channel": "field_sales", "last_pay_method": "cash", "tenure_months": 6,
    "plan_speed_mbps": 100, "plan_months": 1, "price": 799, "discount": 0, "price_per_month": 799,
    "gb_1m": 40, "gb_3m": 120, "gb_trend": 0.33, "active_days_1m": 12, "active_days_trend": 0.5,
    "speed_ratio_3m": 0.45, "speed_missing_3m": 0, "restarts_3m": 12, "devices_max_3m": 5,
    "tickets_30d": 2, "tickets_90d": 4, "reopened_90d": 2, "open_tickets": 1,
    "service_tickets_90d": 4, "avg_fix_hours_90d": 90, "outage_hrs_30d": 25, "outage_hrs_60d": 45,
    "outage_count_60d": 12, "avg_days_late": 12, "max_days_late": 25,
}
LOW_RISK = {**HIGH_RISK, "router_type": "wifi6", "tenure_months": 48, "plan_months": 12,
            "price": 9588, "gb_1m": 200, "gb_3m": 195, "gb_trend": 1.02, "active_days_1m": 30,
            "active_days_trend": 1.0, "speed_ratio_3m": 0.92, "restarts_3m": 1, "tickets_30d": 0,
            "tickets_90d": 0, "reopened_90d": 0, "open_tickets": 0, "service_tickets_90d": 0,
            "avg_fix_hours_90d": None, "outage_hrs_30d": 0, "outage_hrs_60d": 1,
            "outage_count_60d": 1, "avg_days_late": 0, "max_days_late": 0}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["PREDICTION_LOG"] = str(tmp_path_factory.mktemp("logs") / "pred.jsonl")
    from churn import api
    api.LOG_PATH = Path(os.environ["PREDICTION_LOG"])
    with TestClient(api.app) as c:
        yield c


def test_model_card_is_complete():
    card = json.loads((MODEL_DIR / "model_card.json").read_text())
    for key in ("train_sha256", "chosen_model", "assumptions", "test", "reference_stats"):
        assert key in card
    assert card["test"]["roc_auc"] > 0.70          # guard against a broken retrain


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_risk_ordering_makes_sense(client):
    high = client.post("/predict", json=HIGH_RISK).json()
    low = client.post("/predict", json=LOW_RISK).json()
    assert high["churn_probability"] > low["churn_probability"]
    assert high["at_risk"] is True and low["at_risk"] is False


def test_bad_input_returns_422(client):
    assert client.post("/predict", json={**HIGH_RISK, "router_type": "modem"}).status_code == 422
    assert client.post("/predict", json={**HIGH_RISK, "tenure_months": -1}).status_code == 422
    missing = {k: v for k, v in HIGH_RISK.items() if k != "tenure_months"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_and_stats(client):
    r = client.post("/predict/batch", json={"customers": [HIGH_RISK, LOW_RISK] * 20})
    assert r.status_code == 200 and len(r.json()) == 40
    s = client.get("/stats").json()
    assert s["predictions"] >= 40
    assert "tenure_months" in s["numeric_drift"]


def test_drift_alert_fires_on_shifted_inputs(client):
    shifted = {**LOW_RISK, "tenure_months": 90}
    client.post("/predict/batch", json={"customers": [shifted] * 500})
    drift = client.get("/stats").json()["numeric_drift"]
    assert drift["tenure_months"]["alert"] is True


def test_batch_limit(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
