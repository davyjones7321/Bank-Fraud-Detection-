# Implementation Log

## Source Brief

Project 1 from `DOC-20260417-WA0017^.pdf`: Bank Fraud Detection using Machine Learning.

## Implemented Scope

- Generated synthetic transaction logs with fraud below 5%.
- Built an XGBoost fraud classifier with class-imbalance weighting.
- Added threshold optimization to prioritize recall while controlling false positives.
- Saved reusable model artifacts with metrics and feature importance.
- Built a FastAPI prediction service.
- Built a Streamlit analyst dashboard.
- Added pytest coverage for data, model training, scoring, and API behavior.

## Environment

- Conda environment: `env`
- Python path used for verification: `C:\Users\DavyJ\miniconda3\envs\env\python.exe`

## Training Command

```powershell
cd "D:\intership-projects\Bank Fraud"
C:\Users\DavyJ\miniconda3\envs\env\python.exe -m src.fraud_detection.train
```

## Latest Training Metrics

- fraud_rate: 0.0180
- threshold: 0.0300
- recall: 1.0000
- precision: 1.0000
- false_positive_rate: 0.0000
- roc_auc: 1.0000
- pr_auc: 1.0000
- latency_ms_per_transaction: 0.1222

## Test Command

```powershell
cd "D:\intership-projects\Bank Fraud"
C:\Users\DavyJ\miniconda3\envs\env\python.exe -m pytest
```

## Test Result

`3 passed`

## Human or External Work Needed

- Real transaction data requires privacy approval and schema mapping.
- AWS deployment, S3 storage, Lambda inference, Prometheus, Grafana, and drift monitoring require cloud accounts or services.
