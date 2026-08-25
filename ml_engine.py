"""
Training pipeline for RouteMind Analytics.

Reads the shipment mart from DuckDB, trains an XGBoost delay-risk
classifier and an Isolation Forest anomaly detector, computes SHAP-based
explanations for every prediction, and writes the results (plus the
trained model artifacts) back to disk for the API to serve.
"""

import os
import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "routemind_analytics.duckdb")
DB_PATH = os.environ.get("ROUTEMIND_DB_PATH", DEFAULT_DB_PATH)
MODEL_DIR = os.path.dirname(DB_PATH)

CAT_COLS = ["destination", "origin", "carrier", "vehicle_type"]
FEATURE_COLS = [
    "shipping_cost", "order_value", "weight_kg",
    "destination_enc", "origin_enc", "carrier_enc", "vehicle_type_enc",
]
FEATURE_LABELS = {
    "shipping_cost": "Shipping Cost",
    "order_value": "Order Value",
    "weight_kg": "Weight",
    "destination_enc": "Destination Country",
    "origin_enc": "Origin Warehouse",
    "carrier_enc": "Carrier",
    "vehicle_type_enc": "Vehicle Type",
}


def compute_risk_reasons(shap_values: np.ndarray) -> list:
    """For each row, name the feature with the largest SHAP contribution
    to the predicted delay probability, and whether it pushed risk up or
    down. This is read directly off the trained model's SHAP values —
    not a hardcoded rule."""
    abs_shap = np.abs(shap_values)
    top_idx = abs_shap.argmax(axis=1)
    reasons = []
    for row_i, feat_i in enumerate(top_idx):
        feature = FEATURE_COLS[feat_i]
        label = FEATURE_LABELS[feature]
        direction = "increases" if shap_values[row_i, feat_i] > 0 else "decreases"
        reasons.append(f"{label} {direction} delay risk")
    return reasons


def run_ml_pipeline():
    if not os.path.exists(DB_PATH):
        print(f"Database not found at {DB_PATH}. Run download_real_data.py first.")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    conn = duckdb.connect(DB_PATH)

    df = conn.execute("SELECT * FROM mart_shipment_performance").df()
    print(f"Loaded {len(df)} records for training.")

    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X = df[FEATURE_COLS]
    y = df["is_delayed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    print(f"Model performance — Accuracy: {acc:.3f}, F1: {f1:.3f}, ROC-AUC: {auc:.3f}")

    df["predicted_delay_prob"] = np.round(model.predict_proba(X)[:, 1] * 100, 1)

    # SHAP explanations, computed on the same trained model — not a
    # separate/fake rule set. This is what backs the "risk_reason" column
    # surfaced in the dashboard and CSV export.
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):  # some SHAP/XGBoost combos return a list
        shap_values = shap_values[-1]
    df["risk_reason"] = compute_risk_reasons(shap_values)

    iso = IsolationForest(contamination=0.05, random_state=42)
    df["is_anomaly"] = iso.fit_predict(df[["weight_kg", "order_value"]].fillna(0))
    df["is_anomaly"] = df["is_anomaly"].map({1: False, -1: True})

    conn.register("ml_output", df)
    conn.execute("""
        CREATE OR REPLACE TABLE ml_shipment_predictions AS
        SELECT
            shipment_id,
            destination,
            origin,
            carrier,
            vehicle_type,
            ROUND(order_value, 2) AS order_value,
            predicted_delay_prob,
            risk_reason,
            CAST(is_anomaly AS BOOLEAN) AS is_anomaly,
            risk_level,
            actual_delivery_date,
            promised_delivery_date
        FROM ml_output
    """)
    conn.close()

    # Persist the trained model + label encoders so the API can run
    # live predictions for the What-If simulator instead of a stub.
    joblib.dump(model, os.path.join(MODEL_DIR, "delay_model.joblib"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.joblib"))

    print("Training complete. Predictions, SHAP reasons, and model artifacts saved.")


if __name__ == "__main__":
    run_ml_pipeline()
