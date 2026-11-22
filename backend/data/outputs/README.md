# Optimizing Delivery ETAs with Graph-Based Network Intelligence

A full-stack logistics ETA prediction and network intelligence application using **FastAPI**, **Streamlit**, and locally stored analytics/model artifacts.

---

## 🏗️ Architecture Overview

The application follows a decoupled client-server architecture with an isolated service layer and offline model training:

```
Streamlit Enterprise Frontend (Port 8501)
          │
          │ HTTP REST API (Centralized BackendClient)
          ▼
FastAPI Application Layer (Port 8000)
    ├── api/routes/          (REST Endpoints: dashboard, graph, bottlenecks, prediction, routes, scenarios, reports)
    ├── services/            (Business logic & network analytics)
    ├── ml/                  (Inference, ModelRegistry, Preprocessing, GNNs)
    ├── data/                (ETL, Legs & Trips aggregation, Geo parsing)
    └── schemas/             (Pydantic v2 validation models)
          │
          │ Local File-Based Storage (No SQL/NoSQL DB Server)
          ▼
Attached model and analytics outputs
    └── backend/data/outputs/ (processed trips, saved predictions, metrics, graph data, and model files)
```

---

## 📦 Technology Stack

- **Frontend**: Streamlit, HTML5, CSS3, Plotly, PyVis
- **Backend API**: FastAPI, Uvicorn, Pydantic v2
- **Data & Graph Processing**: Pandas, NumPy, NetworkX, PyArrow, SciPy, Statsmodels
- **Machine Learning & Deep Learning**: Scikit-Learn, XGBoost, PyTorch (GraphSAGE & Bidirectional LSTM/GRU), Gensim (Word2Vec)
- **Data Storage**: CSV, Parquet, JSON (Strictly local file-based storage — no external databases)

---

## 📁 Project Directory Structure

```
AP_Project/
├── backend/
│   ├── main.py                     # FastAPI entrypoint with CORS & Lifespan handler
│   ├── api/
│   │   └── routes/
│   │       ├── dashboard.py        # /api/dashboard/summary & /performance
│   │       ├── graph.py            # /api/graph/network, /hubs, /corridors
│   │       ├── bottlenecks.py      # /api/bottlenecks/top-hubs, /delayed-corridors, /centrality
│   │       ├── prediction.py       # /api/prediction/eta, /batch, /model-comparison, /test-results
│   │       ├── route_analysis.py   # /api/routes/ftl-vs-carting
│   │       ├── scenarios.py        # Saved interventions; unsupported simulations return 503
│   │       └── reports.py          # /api/reports/operations, /export
│   ├── services/                   # Service layer isolating business logic
│   ├── ml/
│   │   ├── model_loader.py         # Singleton ModelRegistry (loaded once at startup)
│   │   ├── preprocessing.py        # Feature extraction (prevents data leakage)
│   │   ├── xgboost_model.py        # XGBoost ETA regressor & delay classifier
│   │   ├── node2vec_model.py       # Node2Vec random walk embeddings
│   │   ├── graphsage_model.py      # Load supplied GraphSAGE weights and embeddings
│   │   ├── temporal_model.py       # Temporal checkpoint availability metadata
│   │   └── inference.py            # Unified multi-model inference engine
│   ├── schemas/                    # Pydantic request/response schemas
│   ├── data/                       # Raw loader and ETL pipeline
│   └── utils/                      # Config & structured logging
│
├── frontend/
│   ├── app.py                      # Main executive dashboard
│   ├── api_client/client.py        # Centralized HTTP BackendClient
│   └── pages/
│       ├── 2_Network_Visualization.py  # Interactive directed logistics network graph
│       ├── 3_Bottlenecks.py            # Hub & corridor congestion centrality
│       ├── 4_ETA_Prediction.py         # Live multi-model ETA inference form
│       ├── 5_Model_comparison.py       # Benchmark evaluation (MAE, RMSE, R², SLA)
│       ├── 6_FTL_vs_Carting.py         # Mode performance & distance bucket analysis
│       ├── 7_What_If_Analysis.py       # Delay propagation & alternative route simulator
│       └── 8_Operations_Report.py      # Executive decision memo & JSON export
│
├── backend/data/outputs/           # Runtime analytics, predictions, and model artifacts
│   ├── requirements.txt
│   ├── processed_data.parquet
│   ├── test_predictions.parquet
│   ├── model_metrics.json
│   └── dashboard_stats.json
├── scripts/
│   └── train_models.py             # Standalone offline model training pipeline
├── tests/
│   └── test_api.py                 # Pytest test suite
├── notebooks/                      # Academic notebook backup
├── .env.example
├── .gitignore
└── backend/data/outputs/README.md
```

---

## 🚀 Setup & Installation

### 1. Clone & Set Up Virtual Environment

```powershell
cd "C:\Users\eswar\OneDrive\Desktop\AP_Project"
py -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install -r backend\data\outputs\requirements.txt
```

### 3. Configure Environment Variables

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

---

## 🏋️ Offline Model Training

The app does not require the raw dataset. If you separately want to retrain, place a raw
CSV at `data/delivery_data.csv`, then run:

```powershell
python scripts/train_models.py --data-path data/delivery_data.csv
```

The training script writes its generated files under `backend/data/outputs`. It trains
XGBoost and Node2Vec only; it does not retrain the attached GraphSAGE or temporal model
checkpoints.

The supplied folder already contains processed analytics, benchmark metrics, test
predictions, Node2Vec/GraphSAGE artifacts, and an XGBoost bundle. Saved predictions and
metrics appear on the dashboard. Live ETA inference uses the supplied GraphSAGE checkpoint
with its matching graph, node-feature, edge-feature, and embedding outputs. The model
predicts a corridor delay ratio, which is applied to the user-provided OSRM time to estimate
ETA. This GraphSAGE model does not produce a delay probability. The trained checkpoint's
graph inputs are reconstructed at backend startup and validated against the supplied
GraphSAGE embeddings.

The XGBoost bundle and saved GRU/fusion benchmark metrics are retained as supplied artifacts
and evaluation results. The ETA page's architecture selector exposes only **Graph Network
Analysis**, and its live prediction result reports GraphSAGE as the model used.

---

## 🏃 Running the Application

The full-stack application runs as two independent processes:

### Terminal 1: Start FastAPI Backend

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- API Base URL: `http://localhost:8000`
- Interactive Swagger UI Documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Terminal 2: Start Streamlit Frontend

```powershell
.\venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```
- Web Application UI: `http://localhost:8501`
- Backend status: `http://localhost:8000/health`
- Interactive API documentation: `http://localhost:8000/docs`

---

## 🧠 Models Implemented & Empirical Benchmarks

Evaluated on 4,163 unseen Delhivery test shipments:

| Model (as saved in `model_metrics.json`) | MAE (min) | RMSE | R² | AUC | F1@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OSRM planned time | 168.9484 | 330.2908 | 0.6728 | — | — |
| XGBoost baseline | 55.4818 | 130.5841 | 0.9489 | 0.8701 | 0.6482 |
| GRU sequence only | 52.2502 | 120.6122 | 0.9564 | 0.8860 | 0.6553 |
| Fusion (final) | 49.3612 | 118.3639 | 0.9580 | 0.8895 | 0.6683 |

---

## 🧪 Running Unit Tests

```bash
.\venv\Scripts\python.exe -m pytest tests/ -v
```
The API tests validate:
- Endpoint HTTP status codes and Pydantic response contracts
- Reading dashboard and model outputs from `backend/data/outputs`
- Saved test predictions and precomputed intervention outputs
- Zero-leakage ETA prediction (neither `trip_actual_time` nor future leg outcomes are used as inference inputs)
- Explicit rejection of unsupported live/hub-specific predictions instead of heuristic estimates.
