import os
import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="RouteMind Analytics - Logistics Risk & Anomaly Detection")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("ROUTEMIND_DB_PATH", os.path.join(BASE_DIR, "data", "routemind_analytics.duckdb"))
MODEL_DIR = os.path.dirname(DB_PATH)

# No cookie/session auth is used by this API, so credentials stay off
# while origins stay open for demo access. If auth is added later,
# restrict allow_origins to specific frontend domains before enabling
# allow_credentials.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

coords = {
    "United Kingdom": {"lat": 55.37, "lng": -3.43},
    "UK": {"lat": 55.37, "lng": -3.43},
    "Germany": {"lat": 51.16, "lng": 10.45},
    "France": {"lat": 46.22, "lng": 2.21},
    "EIRE": {"lat": 53.41, "lng": -8.24},
    "Spain": {"lat": 40.46, "lng": -3.74},
    "Netherlands": {"lat": 52.13, "lng": 5.29},
    "Belgium": {"lat": 50.50, "lng": 4.46},
    "Australia": {"lat": -25.27, "lng": 133.77},
    "Portugal": {"lat": 39.39, "lng": -8.22},
    "Switzerland": {"lat": 46.81, "lng": 8.22},
    "Central Warehouse": {"lat": 52.48, "lng": -1.89},
}

FEATURE_COLS = [
    "shipping_cost", "order_value", "weight_kg",
    "destination_enc", "origin_enc", "carrier_enc", "vehicle_type_enc",
]

_model = None
_encoders = None


def get_model_and_encoders():
    """Lazily load the trained model + label encoders (produced by
    ml_engine.py) and cache them for the life of the process."""
    global _model, _encoders
    if _model is None or _encoders is None:
        model_path = os.path.join(MODEL_DIR, "delay_model.joblib")
        encoders_path = os.path.join(MODEL_DIR, "label_encoders.joblib")
        if not (os.path.exists(model_path) and os.path.exists(encoders_path)):
            raise HTTPException(
                status_code=503,
                detail="Model artifacts not found. Run ml_engine.py to train and save the model first.",
            )
        _model = joblib.load(model_path)
        _encoders = joblib.load(encoders_path)
    return _model, _encoders


class QueryReq(BaseModel):
    prompt: str


class SimulationInput(BaseModel):
    carrier: str
    destination: str = "United Kingdom"
    shipping_cost: float
    order_value: float
    weight_kg: float


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/api/kpi-summary")
def get_kpis():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        res = conn.execute("""
            SELECT
                COUNT(*),
                AVG(CASE WHEN predicted_delay_prob < 50 THEN 1 ELSE 0 END) * 100,
                COUNT(CASE WHEN predicted_delay_prob > 70 THEN 1 END),
                COUNT(CASE WHEN is_anomaly THEN 1 END)
            FROM ml_shipment_predictions
        """).fetchone()
        return {
            "total_shipments": res[0] or 0,
            "on_time_rate": f"{round(res[1] or 0, 1)}%",
            "high_risk": res[2] or 0,
            "anomalies": res[3] or 0,
        }
    finally:
        conn.close()


@app.get("/api/anomalies")
def get_table():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        data = conn.execute("""
            SELECT
                shipment_id AS invoice_id,
                destination AS destination_country,
                *
            FROM ml_shipment_predictions
            ORDER BY predicted_delay_prob DESC
            LIMIT 50
        """).df()
        return data.to_dict(orient="records")
    finally:
        conn.close()


@app.get("/api/carrier-summary")
def get_carrier_summary():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        rows = conn.execute("""
            SELECT carrier, COUNT(*) AS shipment_count, AVG(predicted_delay_prob) AS avg_delay_prob
            FROM ml_shipment_predictions
            GROUP BY carrier
            ORDER BY shipment_count DESC
        """).df()
        return rows.to_dict(orient="records")
    finally:
        conn.close()


@app.get("/api/routes-geo")
def get_routes_geo():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        rows = conn.execute("""
            SELECT destination, COUNT(*) as volume, AVG(predicted_delay_prob) as avg_delay
            FROM ml_shipment_predictions
            GROUP BY destination
        """).df().to_dict(orient="records")

        geo_data = []
        for r in rows:
            country = r["destination"]
            if country in coords:
                geo_data.append({
                    "destination": country,
                    "dest_lat": coords[country]["lat"],
                    "dest_lng": coords[country]["lng"],
                    "volume": r["volume"],
                    "avg_delay": round(r["avg_delay"], 1),
                })
        return geo_data
    finally:
        conn.close()


@app.post("/api/simulate-risk")
def simulate_risk(data: SimulationInput):
    model, encoders = get_model_and_encoders()

    def safe_encode(col, value, default):
        le = encoders[col]
        val = value if value in le.classes_ else default
        return int(le.transform([val])[0])

    # Origin isn't collected from the simulator form; a fixed default
    # keeps the prediction reproducible. Vehicle type is derived from
    # weight, matching how it's assigned in the training data.
    origin_default = encoders["origin"].classes_[0]
    vehicle_type = "Heavy Truck" if data.weight_kg > 50 else "Air Express"

    features = pd.DataFrame([{
        "shipping_cost": data.shipping_cost,
        "order_value": data.order_value,
        "weight_kg": data.weight_kg,
        "destination_enc": safe_encode("destination", data.destination, "United Kingdom"),
        "origin_enc": safe_encode("origin", origin_default, origin_default),
        "carrier_enc": safe_encode("carrier", data.carrier, encoders["carrier"].classes_[0]),
        "vehicle_type_enc": safe_encode("vehicle_type", vehicle_type, vehicle_type),
    }])[FEATURE_COLS]

    prob = float(model.predict_proba(features)[0, 1]) * 100
    risk_level = "HIGH" if prob > 60 else "MODERATE" if prob > 30 else "LOW"

    recommendations = {
        "HIGH": "Consider switching carrier or splitting the shipment to reduce weight-based delay risk.",
        "MODERATE": "Monitor this shipment; no immediate action required.",
        "LOW": "Route and carrier configuration look optimal.",
    }

    return {
        "risk_level": risk_level,
        "delay_probability": f"{round(prob, 1)}%",
        "recommendation": recommendations[risk_level],
    }


@app.post("/api/ai-chat")
def ai_agent(req: QueryReq):
    p = req.prompt.lower()
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        if "carrier" in p:
            res = conn.execute("""
                SELECT carrier, COUNT(*) FROM ml_shipment_predictions
                GROUP BY carrier ORDER BY COUNT(*) DESC LIMIT 1
            """).fetchone()
            ans = f"{res[0]} handles the most shipments ({res[1]:,} of them)."
        elif "risk" in p or "highest" in p:
            res = conn.execute(
                "SELECT destination FROM ml_shipment_predictions ORDER BY predicted_delay_prob DESC LIMIT 1"
            ).fetchone()
            ans = f"The highest risk destination is currently {res[0]}."
        elif "total" in p or "revenue" in p:
            res = conn.execute("SELECT SUM(order_value) FROM ml_shipment_predictions").fetchone()
            ans = f"Total analyzed order value is ${res[0]:,.2f}."
        elif "anomal" in p:
            res = conn.execute("SELECT COUNT(*) FROM ml_shipment_predictions WHERE is_anomaly").fetchone()
            ans = f"{res[0]:,} shipments are currently flagged as anomalies."
        else:
            res = conn.execute("SELECT COUNT(*) FROM ml_shipment_predictions").fetchone()
            ans = (
                f"I've analyzed {res[0]:,} shipments. "
                "Try asking about 'highest risk country', 'total revenue', 'top carrier', or 'anomalies'."
            )
        return {"answer": ans}
    finally:
        conn.close()


@app.get("/api/export-report")
def export_report():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        df = conn.execute("SELECT * FROM ml_shipment_predictions").df()
        csv_data = df.to_csv(index=False)
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=RouteMind_Risk_Report.csv"},
        )
    finally:
        conn.close()
