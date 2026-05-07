# Bank Fraud Detection using Machine Learning

This is an end-to-end internship project for real-time transaction fraud scoring. It includes synthetic transaction data, imbalanced ML training, threshold optimization, model artifacts, a FastAPI scoring API, a Streamlit dashboard, and automated tests.

## Business Problem

A digital bank processes high-volume transactions with fraud below 1-5% of total traffic. The goal is to detect suspicious transactions quickly while keeping false alerts low enough for analyst review teams.

## What Is Implemented

- Synthetic transaction log generator with amount, timestamp, type, merchant category, country, device risk, IP risk, account age, and recent velocity.
- XGBoost classifier with class-imbalance weighting.
- Cost-sensitive threshold optimization.
- Real SHAP-based scoring reasons plus Isolation Forest anomaly scoring.
- FastAPI backend for real-time scoring, including `/predict` and `/batch_predict`.
- Streamlit dashboard for analyst-facing review, feature importance, and CSV batch scoring.
- Tests for data generation, training, and API predictions.

## Architecture

```text
Transaction Input -> FastAPI /predict -> XGBoost Pipeline -> SHAP Explainer -> JSON Response
                                                             |
                                                             +-> Isolation Forest anomaly score
                                                                     |
Streamlit Dashboard <------------------------------------------------+
```

## Project Structure

```text
Bank Fraud/
  README.md
  requirements.txt
  docs/model_card.md
  src/fraud_detection/
    api.py
    dashboard.py
    data.py
    model.py
    schemas.py
    train.py
  tests/test_pipeline.py
```

## Environment

Use the Conda environment named `env`:

```powershell
conda activate env
pip install -r "D:\intership-projects\Bank Fraud\requirements.txt"
```

## Train

```powershell
cd "D:\intership-projects\Bank Fraud"
python -m src.fraud_detection.train
```

Training creates:

- `artifacts/fraud_model.joblib`
- `artifacts/sample_transactions.csv`
- `artifacts/training_report.md`

## API

```powershell
cd "D:\intership-projects\Bank Fraud"
uvicorn src.fraud_detection.api:app --reload --port 8001
```

Open API docs at `http://127.0.0.1:8001/docs`.

Endpoints:

- `GET /health`
- `POST /predict`
- `POST /batch_predict`

## Sample Output

```json
{
  "fraud_probability": 0.94,
  "threshold": 0.37,
  "decision": "review",
  "anomaly_score": -0.08,
  "top_reasons": [
    "device_risk_score pushed toward fraud (+1.204)",
    "country_high_risk pushed toward fraud (+0.891)",
    "amount pushed toward fraud (+0.644)"
  ]
}
```

## Dashboard

```powershell
cd "D:\intership-projects\Bank Fraud"
streamlit run src/fraud_detection/dashboard.py
```

## Test

```powershell
cd "D:\intership-projects\Bank Fraud"
pytest
```

## Docker

```powershell
cd "D:\intership-projects\Bank Fraud"
docker-compose up --build
```

## Human Interpretation Needed

No real bank data or credentials are needed for this local version. Human review is required only when replacing the synthetic data with a real dataset, because privacy approval, schema mapping, and fraud-label quality must be checked manually.

## Production Extensions

The PDF mentions AWS, S3, Lambda, Prometheus, Grafana, and drift monitoring. Those require cloud accounts or services, so this local project documents them as next-step deployment work instead of pretending to provision them.
