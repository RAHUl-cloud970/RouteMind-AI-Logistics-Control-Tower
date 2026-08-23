import duckdb
import pandas as pd
from fastapi import FastAPI, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="RouteMind AI - Enterprise Control Tower")

# Path configuration
DB_PATH = r"C:\Users\rahul\OneDrive\Documents\RouteMind AI\data\routemind_analytics.duckdb"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Coordinates Dictionary for Map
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

# Models
class QueryReq(BaseModel):
    prompt: str

class SimulationInput(BaseModel):
    carrier: str
    shipping_cost: float
    order_value: float
    weight_kg: float

@app.get("/")
def home():
    return FileResponse("index.html")

# 1. KPI Summary Endpoint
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
            "anomalies": res[3] or 0
        }
    finally:
        conn.close()

# 2. Table Data Endpoint (aliased so index.html's row.invoice_id /
#    row.destination_country resolve correctly)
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

# 3. Geo-Route Coordinates Endpoint (CRITICAL FOR MAP)
@app.get("/api/routes-geo")
def get_routes_geo():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        query = """
            SELECT destination, COUNT(*) as volume, AVG(predicted_delay_prob) as avg_delay
            FROM ml_shipment_predictions
            GROUP BY destination
        """
        rows = conn.execute(query).df().to_dict(orient="records")

        geo_data = []
        for r in rows:
            country = r['destination']
            if country in coords:
                geo_data.append({
                    "destination": country,
                    "dest_lat": coords[country]["lat"],
                    "dest_lng": coords[country]["lng"],
                    "volume": r["volume"],
                    "avg_delay": round(r["avg_delay"], 1)
                })
        return geo_data
    finally:
        conn.close()

# 4. What-If Risk Simulation Endpoint
@app.post("/api/simulate-risk")
def simulate_risk(data: SimulationInput):
    base_prob = 35.0
    if "Priority" in data.carrier: base_prob -= 10.0
    if data.weight_kg > 100: base_prob += 20.0

    risk_level = "HIGH" if base_prob > 60 else "MODERATE" if base_prob > 30 else "LOW"

    return {
        "risk_level": risk_level,
        "delay_probability": f"{round(base_prob, 1)}%",
        "recommendation": "Switch to Air Express to reduce density-based delay." if risk_level == "HIGH" else "Optimal route."
    }

# 5. Text-to-SQL AI Agent
@app.post("/api/ai-chat")
def ai_agent(req: QueryReq):
    p = req.prompt.lower()
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        if "risk" in p or "highest" in p:
            res = conn.execute(
                "SELECT destination FROM ml_shipment_predictions ORDER BY predicted_delay_prob DESC LIMIT 1"
            ).fetchone()
            ans = f"The highest risk destination is currently **{res[0]}**."
        elif "total" in p or "revenue" in p:
            res = conn.execute("SELECT SUM(order_value) FROM ml_shipment_predictions").fetchone()
            ans = f"Total analyzed order value is **${res[0]:,.2f}**."
        else:
            res = conn.execute("SELECT COUNT(*) FROM ml_shipment_predictions").fetchone()
            ans = f"I've analyzed {res[0]:,} shipments. Try asking about 'highest risk country' or 'total revenue'."
        return {"answer": ans}
    finally:
        conn.close()

# 6. CSV Export Endpoint
@app.get("/api/export-report")
def export_report():
    conn = duckdb.connect(DB_PATH, read_only=True)
    try:
        df = conn.execute("SELECT * FROM ml_shipment_predictions").df()
        csv_data = df.to_csv(index=False)
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=RouteMind_Risk_Report.csv"}
        )
    finally:
        conn.close()