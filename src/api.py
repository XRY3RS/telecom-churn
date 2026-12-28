"""FastAPI service for real-time churn scoring and retention suggestions.

Start with: uvicorn src.api:app --reload
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config, data

app = FastAPI(title="Telecom Churn Prediction API", version="1.0.0")


class CustomerInput(BaseModel):
    """One subscriber's usage profile (UCI Iranian Churn feature naming)."""
    Call_Failure: int = Field(..., ge=0, le=100, description="Failed call attempts")
    Complains: int = Field(0, ge=0, le=1, description="Has filed a complaint (0/1)")
    Subscription_Length: int = Field(..., ge=1, le=60, description="Months subscribed")
    Charge_Amount: int = Field(0, ge=0, le=10, description="Tariff charge bucket")
    Seconds_of_Use: int = Field(..., ge=0, le=50000)
    Frequency_of_use: int = Field(..., ge=0, le=500)
    Frequency_of_SMS: int = Field(..., ge=0, le=1000)
    Distinct_Called_Numbers: int = Field(..., ge=0, le=200)
    Age_Group: int = Field(3, ge=1, le=5)
    Tariff_Plan: int = Field(1, ge=1, le=2, description="1=Prepaid, 2=Postpaid")
    Status: int = Field(1, ge=1, le=2, description="1=Active, 2=Suspended")
    Age: int = Field(..., ge=15, le=70)
    Customer_Value: float = Field(..., ge=0, le=5000)


class BatchInput(BaseModel):
    customers: list[CustomerInput] = Field(..., min_length=1)


@lru_cache(maxsize=1)
def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact missing. Run `python -m src.train` first.")
    return joblib.load(config.MODEL_PATH)


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    if not config.METRICS_PATH.exists():
        return {}
    with open(config.METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _frame(customers: list[CustomerInput]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump() for c in customers])
    df.columns = [c.replace("_", " ") for c in df.columns]
    return data.add_features(df)


def _risk_signals(row: pd.Series) -> tuple[list[str], list[str]]:
    """Rule-based notes for the retention desk (not model feature attribution)."""
    signals, actions = [], []
    if row["Complains"] == 1:
        signals.append("open complaint")
        actions.append("Escalate to a senior support agent within 24h")
    if row["Status"] == 2:
        signals.append("suspended line")
        actions.append("Call to reactivate before the account lapses")
    if row["Call Failure"] >= 5:
        signals.append(f"{int(row['Call Failure'])} failed calls")
        actions.append("Check network quality in the caller's area")
    if row["Subscription Length"] <= 8:
        signals.append("early lifecycle (<= 8 months)")
        actions.append("Offer a loyalty discount or bundle")
    if row["Customer Value"] >= 800:
        signals.append("high-value subscriber")
        actions.append("Route to VIP retention instead of self-serve offers")
    return signals, actions


def _score(customers: list[CustomerInput]) -> list[dict]:
    try:
        pipe = load_model()
        threshold = load_metrics().get("tuned_threshold", {}).get("threshold", 0.5)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    X = _frame(customers)
    probs = pipe.predict_proba(X)[:, 1]
    results = []
    for row, prob in zip(X.to_dict("records"), probs):
        p = float(prob)
        signals, actions = _risk_signals(pd.Series(row))
        results.append({
            "churn_probability": round(p, 4),
            "churn_prediction": bool(p >= threshold),
            "risk_segment": "high" if p >= 0.6 else "medium" if p >= 0.2 else "low",
            "risk_signals": signals,
            "retention_actions": actions,
        })
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": config.MODEL_PATH.exists()}


@app.get("/model/info")
def model_info():
    m = load_metrics()
    return {
        "model": "XGBClassifier + SMOTE + OneHotEncoder",
        "default_threshold_metrics": m.get("default_threshold"),
        "tuned_threshold_metrics": m.get("tuned_threshold"),
        "best_params": m.get("best_params"),
    }


@app.post("/predict")
def predict(customer: CustomerInput):
    return _score([customer])[0]


@app.post("/predict/batch")
def predict_batch(payload: BatchInput):
    results = _score(payload.customers)
    probs = [r["churn_probability"] for r in results]
    by_status: dict[int, list[float]] = {}
    for c, p in zip(payload.customers, probs):
        by_status.setdefault(c.Status, []).append(p)
    return {
        "predictions": results,
        "summary": {
            "customers_scored": len(results),
            "high_risk_count": sum(r["risk_segment"] == "high" for r in results),
            "mean_churn_probability": round(float(np.mean(probs)), 4),
            "mean_probability_by_status": {
                str(k): round(float(np.mean(v)), 4) for k, v in by_status.items()
            },
        },
    }
