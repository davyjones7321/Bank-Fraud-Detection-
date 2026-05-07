from __future__ import annotations

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    amount: float = Field(gt=0)
    hour: int = Field(ge=0, le=23)
    transaction_type: str
    merchant_category: str
    country: str
    device_risk_score: float = Field(ge=0, le=1)
    ip_risk_score: float = Field(ge=0, le=1)
    account_age_days: int = Field(ge=0)
    transactions_last_24h: int = Field(ge=0)
    avg_amount_30d: float = Field(gt=0)


class BatchTransactionRequest(BaseModel):
    transactions: list[Transaction]
