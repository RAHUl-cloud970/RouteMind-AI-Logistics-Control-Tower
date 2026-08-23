import duckdb
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

DB_PATH = r"C:\Users\rahul\OneDrive\Documents\RouteMind AI\data\routemind_analytics.duckdb"


def run_ml_pipeline():
    if not os.path.exists(DB_PATH):
        print("❌ Database not found! Run download_real_data.py first.")
        return

    conn = duckdb.connect(DB_PATH)

    df = conn.execute("SELECT * FROM mart_shipment_performance").df()
    print(f"📊 Processing {len(df)} records for ML...")

    # Now that is_delayed is probabilistic (not a deterministic formula),
    # destination/origin are legitimate features again -- no leakage,
    # since no feature set can perfectly reconstruct a randomly-sampled label.
    cat_cols = ["destination", "origin", "carrier", "vehicle_type"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    feature_cols = [
        "shipping_cost", "order_value", "weight_kg",
        "destination_enc", "origin_enc", "carrier_enc", "vehicle_type_enc",
    ]
    X = df[feature_cols]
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
    print(f"✅ Model trained — Accuracy: {acc:.3f}, F1: {f1:.3f}, ROC-AUC: {auc:.3f}")
    print("   (Expect a realistic ~0.65-0.85 range now, not ~1.0 -- that's the fix working.)")

    df["predicted_delay_prob"] = np.round(model.predict_proba(X)[:, 1] * 100, 1)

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
            CAST(is_anomaly AS BOOLEAN) AS is_anomaly,
            risk_level,
            actual_delivery_date,
            promised_delivery_date
        FROM ml_output
    """)

    conn.close()
    print("✅ Success! Realistic, non-leaky XGBoost predictions + anomaly flags saved.")


if __name__ == "__main__":
    run_ml_pipeline()