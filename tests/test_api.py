import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)
SAMPLES = json.loads((Path(__file__).resolve().parent.parent / "examples" / "sample_customers.json").read_text())


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    assert r.json()["model"] == "XGBClassifier + SMOTE + OneHotEncoder"


def test_single_prediction():
    r = client.post("/predict", json=SAMPLES[2])
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)
    assert body["risk_segment"] in {"low", "medium", "high"}
    assert "risk_signals" in body and "retention_actions" in body


def test_batch_prediction_and_summary():
    r = client.post("/predict/batch", json={"customers": SAMPLES})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == len(SAMPLES)
    assert body["summary"]["customers_scored"] == len(SAMPLES)
    assert body["summary"]["high_risk_count"] == sum(
        p["risk_segment"] == "high" for p in body["predictions"]
    )


def test_input_validation():
    bad = dict(SAMPLES[0], Age=5)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
