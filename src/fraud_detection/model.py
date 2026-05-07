from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


NUMERIC_FEATURES = [
    "amount",
    "hour",
    "device_risk_score",
    "ip_risk_score",
    "account_age_days",
    "transactions_last_24h",
    "avg_amount_30d",
]
CATEGORICAL_FEATURES = ["transaction_type", "merchant_category", "country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class TrainingResult:
    artifact_path: Path
    metrics: dict[str, float]


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=2,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def optimize_threshold(y_true: np.ndarray, probabilities: np.ndarray, max_fpr: float = 0.05) -> float:
    best_threshold = 0.5
    best_recall = -1.0
    for threshold in np.linspace(0.03, 0.95, 185):
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)
        recall = tp / max(tp + fn, 1)
        if fpr <= max_fpr and recall > best_recall:
            best_threshold = float(threshold)
            best_recall = float(recall)
    return best_threshold


def _feature_importance(pipeline: Pipeline) -> dict[str, float]:
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    pairs = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
    return {name.replace("numeric__", "").replace("categorical__", ""): float(value) for name, value in pairs[:12]}


def train_model(data: pd.DataFrame, artifact_path: Path) -> TrainingResult:
    X = data[FEATURES]
    y = data["is_fraud"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)
    positive_rate = y_train.mean()
    scale_pos_weight = (1 - positive_rate) / max(positive_rate, 1e-6)
    pipeline = build_pipeline(scale_pos_weight=scale_pos_weight)
    pipeline.fit(X_train, y_train)
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed_train = preprocessor.transform(X_train)
    transformed_test = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    legit_mask = y_train.to_numpy() == 0
    iso_forest = IsolationForest(contamination=0.015, random_state=42, n_jobs=2)
    iso_forest.fit(transformed_train[legit_mask])

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    threshold = optimize_threshold(y_test.to_numpy(), probabilities)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    start = perf_counter()
    pipeline.predict_proba(X_test.head(200))
    latency_ms = ((perf_counter() - start) / 200) * 1000

    metrics = {
        "fraud_rate": float(y.mean()),
        "threshold": threshold,
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "latency_ms_per_transaction": float(latency_ms),
    }
    artifact = {
        "pipeline": pipeline,
        "explainer": explainer,
        "feature_names": feature_names,
        "iso_forest": iso_forest,
        "threshold": threshold,
        "metrics": metrics,
        "feature_importance": _feature_importance(pipeline),
        "numeric_reference": X_train[NUMERIC_FEATURES].mean().to_dict(),
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return TrainingResult(artifact_path=artifact_path, metrics=metrics)


def load_artifact(path: Path) -> dict:
    return joblib.load(path)


def score_transaction(artifact: dict, transaction: dict) -> dict:
    row = pd.DataFrame([transaction])[FEATURES]
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    preprocessor = artifact["pipeline"].named_steps["preprocessor"]
    transformed_row = preprocessor.transform(row)
    shap_values = artifact["explainer"].shap_values(transformed_row)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_row = np.asarray(shap_values)[0]
    feature_names = artifact.get("feature_names") or preprocessor.get_feature_names_out().tolist()
    ranked = sorted(zip(feature_names, shap_row), key=lambda item: abs(float(item[1])), reverse=True)
    reasons = []
    for name, value in ranked[:3]:
        clean_name = name.replace("numeric__", "").replace("categorical__", "")
        direction = "toward fraud" if float(value) >= 0 else "toward approval"
        reasons.append(f"{clean_name} pushed {direction} ({float(value):+.3f})")
    anomaly_score = float(artifact["iso_forest"].decision_function(transformed_row)[0])
    return {
        "fraud_probability": probability,
        "threshold": threshold,
        "decision": "review" if probability >= threshold else "approve",
        "anomaly_score": anomaly_score,
        "top_reasons": reasons,
    }
