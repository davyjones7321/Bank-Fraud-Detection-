from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.fraud_detection.model import load_artifact, score_transaction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "fraud_model.joblib"

st.set_page_config(page_title="Fraud Analyst Console", layout="wide")
st.title("Bank Fraud Detection")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact missing. Run `python -m src.fraud_detection.train` first.")
    st.stop()

artifact = load_artifact(ARTIFACT_PATH)
metrics = artifact["metrics"]
view = st.sidebar.radio("View", ["Single Transaction", "Feature Importance", "Batch Scoring"])

if view == "Single Transaction":
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Transaction")
        transaction = {
            "amount": st.number_input("Amount", min_value=1.0, value=9800.0),
            "hour": st.slider("Hour", 0, 23, 2),
            "transaction_type": st.selectbox("Transaction type", ["card", "transfer", "atm", "pos", "online"], index=1),
            "merchant_category": st.selectbox("Merchant category", ["grocery", "electronics", "travel", "crypto", "gaming", "fuel", "fashion"], index=3),
            "country": st.selectbox("Country risk", ["domestic", "trusted_foreign", "medium_risk", "high_risk"], index=3),
            "device_risk_score": st.slider("Device risk score", 0.0, 1.0, 0.91),
            "ip_risk_score": st.slider("IP risk score", 0.0, 1.0, 0.88),
            "account_age_days": st.number_input("Account age days", min_value=0, value=12),
            "transactions_last_24h": st.number_input("Transactions last 24h", min_value=0, value=18),
            "avg_amount_30d": st.number_input("Average amount 30d", min_value=1.0, value=450.0),
        }

    with right:
        st.subheader("Model Metrics")
        st.metric("Recall", f"{metrics['recall']:.1%}")
        st.metric("False positive rate", f"{metrics['false_positive_rate']:.1%}")
        st.metric("Latency", f"{metrics['latency_ms_per_transaction']:.2f} ms")

    if st.button("Score transaction", type="primary"):
        result = score_transaction(artifact, transaction)
        st.subheader(result["decision"].upper())
        st.progress(result["fraud_probability"])
        score_left, score_right = st.columns(2)
        score_left.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
        score_right.metric("Anomaly score", f"{result['anomaly_score']:.3f}")
        st.write(f"Decision threshold: `{result['threshold']:.2%}`")
        st.write("Top reasons")
        for reason in result["top_reasons"]:
            st.write(f"- {reason}")

elif view == "Feature Importance":
    st.subheader("Feature Importance")
    importance = artifact.get("feature_importance", {})
    st.bar_chart(importance, horizontal=True)
    metric_cols = st.columns(3)
    metric_cols[0].metric("Recall", f"{metrics['recall']:.1%}")
    metric_cols[1].metric("Precision", f"{metrics['precision']:.1%}")
    metric_cols[2].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

else:
    st.subheader("Batch Scoring")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch = __import__("pandas").read_csv(uploaded)
        required_columns = [
            "amount",
            "hour",
            "transaction_type",
            "merchant_category",
            "country",
            "device_risk_score",
            "ip_risk_score",
            "account_age_days",
            "transactions_last_24h",
            "avg_amount_30d",
        ]
        missing = [column for column in required_columns if column not in batch.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            results = batch.apply(lambda row: score_transaction(artifact, row.to_dict()), axis=1, result_type="expand")
            combined = batch.join(results)
            st.dataframe(
                combined.style.apply(
                    lambda row: ["background-color: #ffd7d7" if row["decision"] == "review" else "background-color: #dcfce7"] * len(row),
                    axis=1,
                ),
                use_container_width=True,
            )
            st.download_button(
                "Download scored results",
                combined.to_csv(index=False).encode("utf-8"),
                file_name="fraud_batch_predictions.csv",
                mime="text/csv",
            )
