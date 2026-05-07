from pathlib import Path
import sys

import joblib
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fraud_detection import api
from src.fraud_detection.data import generate_transactions
from src.fraud_detection.model import score_transaction, train_model


def test_data_generation():
    data = generate_transactions(n_rows=500, random_state=7)
    assert data.shape == (500, 11)
    assert "is_fraud" in data.columns
    assert 0.01 <= data["is_fraud"].mean() <= 0.05


def test_training_and_scoring(tmp_path):
    data = generate_transactions(n_rows=500, random_state=11)
    result = train_model(data, tmp_path / "fraud_model.joblib")
    assert Path(result.artifact_path).exists()
    assert result.metrics["recall"] > 0.5

    artifact = joblib.load(result.artifact_path)
    sample = data.drop(columns=["is_fraud"]).iloc[0].to_dict()
    scored = score_transaction(artifact, sample)
    assert 0 <= scored["fraud_probability"] <= 1
    assert scored["decision"] in {"approve", "review"}
    assert "anomaly_score" in scored
    assert len(scored["top_reasons"]) == 3


def test_api_predict_with_injected_artifact(tmp_path):
    data = generate_transactions(n_rows=500, random_state=21)
    result = train_model(data, tmp_path / "fraud_model.joblib")
    api._artifact = joblib.load(result.artifact_path)
    client = TestClient(api.app)
    response = client.post(
        "/predict",
        json={
            "amount": 9800,
            "hour": 2,
            "transaction_type": "transfer",
            "merchant_category": "crypto",
            "country": "high_risk",
            "device_risk_score": 0.91,
            "ip_risk_score": 0.88,
            "account_age_days": 12,
            "transactions_last_24h": 18,
            "avg_amount_30d": 450,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"approve", "review"}


def test_batch_predict_with_injected_artifact(tmp_path):
    data = generate_transactions(n_rows=500, random_state=24)
    result = train_model(data, tmp_path / "fraud_model.joblib")
    api._artifact = joblib.load(result.artifact_path)
    client = TestClient(api.app)
    payload = {
        "transactions": [
            data.drop(columns=["is_fraud"]).iloc[0].to_dict(),
            data.drop(columns=["is_fraud"]).iloc[1].to_dict(),
            data.drop(columns=["is_fraud"]).iloc[2].to_dict(),
        ]
    }
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 200
    assert len(response.json()) == 3
