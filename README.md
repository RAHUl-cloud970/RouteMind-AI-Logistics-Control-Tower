# 🚚 RouteMind AI — Enterprise Logistics Control Tower

An end-to-end predictive analytics and supply chain risk control dashboard. **RouteMind AI** ingests shipment data, predicts delay probabilities using Machine Learning, detects operational anomalies, and enables interactive "What-If" logistics simulation and Natural Language SQL queries via an integrated AI Agent.

---

## 🌟 Key Features

- **Interactive Control Tower Dashboard:** Built with Tailwind CSS and Chart.js for real-time visualization of KPIs, volume trends, and delay probabilities.
- **Geospatial Route Risk Map:** Powered by Leaflet JS, rendering real-time high-risk (red) vs. optimal (blue) transit routes globally.
- **ML-Powered Delay & Anomaly Detection:**
  - **XGBoost Classifier:** Predicts delay probabilities for active shipments based on carrier, route, weight, and order parameters.
  - **Isolation Forest:** Automatically flags operational and financial anomalies.
- **What-If Risk Simulator:** Allows logistics managers to test carrier, weight, and cost configurations prior to dispatch to estimate delay risk grades.
- **Text-to-SQL AI Agent:** Conversational interface querying DuckDB using natural language prompts to surface instant business intelligence.
- **Data Export:** Integrated one-click CSV report export engine for offline risk reporting.

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, Python 3.10+, Uvicorn
- **Database & Ingestion:** DuckDB, Pandas
- **Machine Learning:** Scikit-Learn, Isolation Forest, XGBoost
- **Frontend:** HTML5, Tailwind CSS, JS (ES6+), Leaflet JS, Chart.js

---

## 📊 API Reference Endpoints

| Method | Endpoint             | Description                                             |
| :----- | :------------------- | :------------------------------------------------------ |
| `GET`  | `/api/kpi-summary`   | Returns high-level metrics                              |
| `GET`  | `/api/anomalies`     | Fetches filtered high-risk and anomaly records          |
| `GET`  | `/api/routes-geo`    | Provides origin/destination coordinates for Leaflet map |
| `POST` | `/api/simulate-risk` | Runs real-time ML risk prediction                       |
| `POST` | `/api/ai-chat`       | Natural language Text-to-SQL query processor            |
| `GET`  | `/api/export-report` | Downloads CSV export of high-risk shipments             |

---

## 👤 Author

- **GitHub:** [@RAHUl-cloud970](https://github.com/RAHUl-cloud970)
