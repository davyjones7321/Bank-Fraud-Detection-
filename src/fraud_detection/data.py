from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TRANSACTION_TYPES = ["card", "transfer", "atm", "pos", "online"]
MERCHANT_CATEGORIES = ["grocery", "electronics", "travel", "crypto", "gaming", "fuel", "fashion"]
COUNTRIES = ["domestic", "trusted_foreign", "medium_risk", "high_risk"]


def generate_transactions(n_rows: int = 8000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    transaction_type = rng.choice(TRANSACTION_TYPES, n_rows, p=[0.30, 0.15, 0.10, 0.20, 0.25])
    merchant_category = rng.choice(MERCHANT_CATEGORIES, n_rows, p=[0.24, 0.15, 0.10, 0.08, 0.10, 0.16, 0.17])
    country = rng.choice(COUNTRIES, n_rows, p=[0.78, 0.12, 0.07, 0.03])
    hour = rng.integers(0, 24, n_rows)
    account_age_days = np.clip(rng.gamma(4.0, 180.0, n_rows), 1, 4000).round()
    avg_amount_30d = np.clip(rng.lognormal(5.4, 0.65, n_rows), 25, 6000)
    amount = np.clip(avg_amount_30d * rng.lognormal(0.0, 0.85, n_rows), 2, 25000)
    device_risk_score = rng.beta(1.4, 8.5, n_rows)
    ip_risk_score = rng.beta(1.6, 7.8, n_rows)
    transactions_last_24h = rng.poisson(4, n_rows)

    is_fraud = np.zeros(n_rows, dtype=int)
    fraud_indices = rng.choice(n_rows, size=max(5, int(n_rows * 0.018)), replace=False)
    is_fraud[fraud_indices] = 1

    # Inject learnable fraud behavior while keeping overlap with normal traffic.
    amount[fraud_indices] = np.clip(avg_amount_30d[fraud_indices] * rng.uniform(4.5, 11.0, len(fraud_indices)), 600, 25000)
    hour[fraud_indices] = rng.choice([0, 1, 2, 3, 4, 22, 23], len(fraud_indices))
    transaction_type[fraud_indices] = rng.choice(["transfer", "online", "card"], len(fraud_indices), p=[0.55, 0.30, 0.15])
    merchant_category[fraud_indices] = rng.choice(["crypto", "gaming", "electronics"], len(fraud_indices), p=[0.45, 0.30, 0.25])
    country[fraud_indices] = rng.choice(["high_risk", "medium_risk", "trusted_foreign"], len(fraud_indices), p=[0.62, 0.25, 0.13])
    device_risk_score[fraud_indices] = rng.uniform(0.70, 0.99, len(fraud_indices))
    ip_risk_score[fraud_indices] = rng.uniform(0.68, 0.98, len(fraud_indices))
    account_age_days[fraud_indices] = rng.integers(1, 70, len(fraud_indices))
    transactions_last_24h[fraud_indices] = rng.integers(9, 28, len(fraud_indices))

    return pd.DataFrame(
        {
            "amount": amount.round(2),
            "hour": hour,
            "transaction_type": transaction_type,
            "merchant_category": merchant_category,
            "country": country,
            "device_risk_score": device_risk_score.round(4),
            "ip_risk_score": ip_risk_score.round(4),
            "account_age_days": account_age_days.astype(int),
            "transactions_last_24h": transactions_last_24h,
            "avg_amount_30d": avg_amount_30d.round(2),
            "is_fraud": is_fraud,
        }
    )


def save_sample_dataset(path: Path, n_rows: int = 2000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_transactions(n_rows=n_rows)
    data.to_csv(path, index=False)
    return path
