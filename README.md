# RouteMind Analytics — Logistics Risk Analytics Platform

An end-to-end analytics platform that ingests shipment data, predicts delay risk with a trained machine learning model, explains each prediction, detects operational anomalies, and exposes everything through a FastAPI backend and an interactive dashboard.

## Overview

RouteMind Analytics processes retail/logistics transaction data into a DuckDB analytics mart, trains an XGBoost classifier to estimate delay probability per shipment, and uses SHAP to explain which factor drove each prediction. An Isolation Forest flags operational anomalies on cost and weight. Results are served through a REST API and visualized on a control-tower style dashboard.

## Features

- **Delay Risk Prediction** — XGBoost classifier trained on shipping cost, order value, weight, carrier, origin, destination, and vehicle type, with an evaluated accuracy/F1/ROC-AUC reported at training time.
- **Model Explainability (SHAP)** — every prediction includes the single feature that most influenced it and its direction of effect (e.g. "Weight increases delay risk"), computed directly from the trained model's SHAP values.
- **Anomaly Detection** — Isolation Forest flags shipments with unusual cost/weight combinations.
- **What-If Risk Simulator** — runs the same trained model on manually entered carrier, destination, order value, and weight to return a live delay probability and risk grade.
- **Query Assistant** — a keyword-matched lookup endpoint that answers a fixed set of questions (highest-risk destination, total order value, top carrier, anomaly count) against the DuckDB predictions table. This is deterministic keyword matching, not an LLM-based agent.
- **Geospatial Risk Map** — destination-level shipment volume and average delay probability rendered on an interactive Leaflet map.
- **CSV Export** — one-click download of the full predictions table.

## Tech Stack

- **Backend:** FastAPI, Python 3.10+, Uvicorn
- **Data & Storage:** DuckDB, Pandas
- **Machine Learning:** XGBoost, scikit-learn (Isolation Forest), SHAP
- **Frontend:** HTML5, Tailwind CSS, Chart.js, Leaflet.js

## Project Structure

| File | Purpose |
|---|---|
| `download_real_data.py` | Builds the `mart_shipment_performance` analytics table from the source Excel dataset. |
| `ml_engine.py` | Trains the XGBoost model, computes SHAP explanations, runs anomaly detection, and saves predictions + model artifacts. |
| `main.py` | FastAPI application serving the dashboard and REST API. |
| `ingest_pipeline.py` | Alternate Prefect-based raw ingestion flow (writes to a `raw` schema). Not part of the default pipeline below — kept as a separate ingestion path. |
| `index.html` | Dashboard frontend. |

## Setup & Running Locally

The database path is controlled by the `ROUTEMIND_DB_PATH` environment variable (defaults to `./data/routemind_analytics.duckdb`). Model artifacts are saved alongside it.

```bash
pip install -r requirements.txt

# 1. Build the analytics mart from the source data
python download_real_data.py

# 2. Train the model, compute SHAP explanations, save predictions + model
python ml_engine.py

# 3. Start the API and dashboard
uvicorn main:app --reload
```

Open `http://localhost:8000`.

## Deployment

The Docker image is self-contained: the build runs `download_real_data.py` and `ml_engine.py` during `docker build`, so the container has a trained model and populated database on first start — no manual setup step after deploy.

**Railway / Render (Dockerfile-based deploy):**
1. Push this repository to GitHub.
2. Create a new service on the platform and connect it to this repository — the Dockerfile is detected automatically.
3. No environment variables are required by default.
4. Deploy. The first build takes longer than usual since it trains the model at build time.

**Note on scale:** DuckDB here is an embedded, file-based database baked into the image at build time — appropriate for a single-instance analytics/portfolio deployment. A multi-instance production setup would use a persistent volume instead of rebuilding the database on every deploy.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/kpi-summary` | Aggregate KPIs (total shipments, on-time rate, high-risk count, anomaly count). |
| `GET` | `/api/anomalies` | Top 50 shipments by predicted delay probability, including SHAP-based risk reason. |
| `GET` | `/api/carrier-summary` | Shipment count and average delay probability per carrier. |
| `GET` | `/api/routes-geo` | Destination-level coordinates, volume, and average delay for the map. |
| `POST` | `/api/simulate-risk` | Runs the trained model on user-supplied carrier/destination/value/weight inputs. |
| `POST` | `/api/ai-chat` | Keyword-matched Q&A against the predictions table. |
| `GET` | `/api/export-report` | CSV export of the full predictions table. |

## Author

- **GitHub:** [@RAHUl-cloud970](https://github.com/RAHUl-cloud970)
