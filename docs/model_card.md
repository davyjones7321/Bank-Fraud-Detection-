# Model Card: Bank Fraud Detection

## Intended Use

This model scores transactions for fraud-review triage. It is suitable for demos, portfolio review, and local API testing. It should not be used to block real customers without analyst review, compliance approval, and production monitoring.

## Data

The project uses generated transaction data with realistic fraud signals:

- high amount compared with customer baseline
- risky device and IP scores
- new accounts
- unusual night activity
- high transaction velocity
- risky merchant categories and countries

## Model

- Algorithm: XGBoost binary classifier
- Preprocessing: standard scaling for numeric features and one-hot encoding for categorical features
- Imbalance handling: positive-class weighting
- Threshold: selected on validation data to maximize fraud recall under a target false-positive-rate limit

## Metrics

The training script records recall, precision, false positive rate, ROC AUC, PR AUC, selected threshold, fraud rate, and estimated per-transaction latency.

## Explainability

The API returns a compact explanation with the strongest risk signals relative to training baselines and model feature importance. SHAP is included in the environment for deeper analysis notebooks.

## Limitations

Synthetic fraud is useful for implementation practice but cannot capture all real fraud behavior. A production system needs approved historical data, audit logging, drift monitoring, privacy controls, and analyst feedback loops.
