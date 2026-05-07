from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from .model import load_artifact, score_transaction
from .schemas import BatchTransactionRequest, Transaction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "fraud_model.joblib"

app = FastAPI(title="Bank Fraud Detection API", version="1.0.0")
_artifact: dict | None = None


def get_artifact() -> dict:
    global _artifact
    if _artifact is None:
        if not ARTIFACT_PATH.exists():
            raise HTTPException(status_code=503, detail="Model artifact missing. Run python -m src.fraud_detection.train first.")
        _artifact = load_artifact(ARTIFACT_PATH)
    return _artifact


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_ready": str(ARTIFACT_PATH.exists()).lower()}


@app.post("/predict")
def predict(transaction: Transaction) -> dict:
    return score_transaction(get_artifact(), transaction.model_dump())


@app.post("/batch_predict")
def batch_predict(batch: BatchTransactionRequest) -> list[dict]:
    artifact = get_artifact()
    return [score_transaction(artifact, transaction.model_dump()) for transaction in batch.transactions]
