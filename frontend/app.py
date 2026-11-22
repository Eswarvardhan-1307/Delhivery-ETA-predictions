import sys
from pathlib import Path

# Ensure the frontend directory is on sys.path so api_client can be imported
# by both app.py and all pages/
_FRONTEND_DIR = Path(__file__).resolve().parent
if str(_FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css, metric_card

st.set_page_config(
    page_title="Logistics Network Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📦 Logistics Intelligence")
    st.markdown("**Delhivery ETA Prediction Platform**")
    st.markdown("*Graph Neural Network + ML Pipeline*")

    is_live = BackendClient.check_health()
    if is_live:
        st.success("🟢 Backend Connected (Port 8000)")
    else:
        st.error("🔴 Backend Offline")
        st.code(
            r".\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000",
            language="powershell",
        )

    st.markdown("---")
    st.markdown("""
**Navigation:**
- 🌐 Network Graph
- 🚦 Bottleneck Analysis
- ⏱️ ETA Prediction
- 📊 Model Comparison
- 🚚 FTL vs Carting
- 🔮 What-If Scenarios
- 📑 Operations Report
    """)
    st.markdown("---")
    st.caption("Academic Project — Graph-Based Logistics ETA")

# ── Page Header ───────────────────────────────────────────────────────────────
st.title("📦 Logistics Network Intelligence Platform")
st.markdown("##### Logistics Network Analytics & ETA Prediction | Delhivery Operational Network")

# ── Fetch data ────────────────────────────────────────────────────────────────
data = BackendClient.get_dashboard_summary()

if not data:
    st.warning(
        "⚠️ **Backend not reachable.** Start the FastAPI server in a separate terminal:\n\n"
        "```bash\nuvicorn backend.main:app --reload --port 8000\n```\n\n"
        "Then refresh this page."
    )
    st.stop()

st.markdown("---")
st.caption(
    "Dashboard analytics, benchmarks, and held-out predictions are read from "
    "`backend/data/outputs`; they are saved model outputs, not a live shipment feed."
)

# ── Row 1 — Primary KPIs ──────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(metric_card("Total Shipments Monitored", f"{data['total_trips']:,}", "#3498db"), unsafe_allow_html=True)
with c2:
    st.markdown(metric_card("Active Logistics Hubs", f"{data['total_hubs']:,}", "#9b59b6"), unsafe_allow_html=True)
with c3:
    st.markdown(metric_card("Monitored Corridors", f"{data['total_corridors']:,}", "#2ecc71"), unsafe_allow_html=True)
with c4:
    perf_text = data["overall_performance"]
    # Shorten for display
    if len(perf_text) > 22:
        perf_text = perf_text[:22] + "…"
    st.markdown(metric_card("Network Status", perf_text, "#e67e22"), unsafe_allow_html=True)

# ── Row 2 — Secondary KPIs ────────────────────────────────────────────────────
r1, r2, r3, r4 = st.columns(4)
avg_actual = data["avg_actual_time"]
avg_osrm = data["avg_osrm_time"]
excess = avg_actual - avg_osrm
with r1:
    st.metric("Avg Actual Transit Time", f"{avg_actual:.1f} min",
              delta=f"+{excess:.1f} min excess", delta_color="inverse")
with r2:
    st.metric("Avg OSRM Planned Time", f"{avg_osrm:.1f} min")
with r3:
    st.metric("Mean Network Delay Ratio", f"{data['avg_delay_ratio']:.2f}×",
              help="Actual Time / OSRM Planned Time. 1.0 = on time.")
with r4:
    sla_pct = data["sla_breach_pct"]
    st.metric("SLA Breach Rate", f"{sla_pct:.1f}%")

st.markdown("---")

# ── Performance Breakdown Chart ───────────────────────────────────────────────
st.subheader("📈 Delay Ratio by Departure Hour (All Modes)")
perf_data = BackendClient.get_dashboard_performance()

if perf_data:
    df_perf = pd.DataFrame(perf_data)
    try:
        import plotly.express as px
        fig = px.line(
            df_perf,
            x="hour",
            y=["Carting_delay_ratio", "FTL_delay_ratio", "all_delay_ratio"],
            labels={
                "value": "Delay Ratio (Actual / Planned)",
                "hour": "Hour of Day (0–23)",
                "variable": "Route Mode"
            },
            title="Corridor Delay Ratio Across 24-Hour Cycle (Carting vs FTL vs All)",
            markers=True,
            color_discrete_map={
                "Carting_delay_ratio": "#e74c3c",
                "FTL_delay_ratio": "#2ecc71",
                "all_delay_ratio": "#3498db",
            }
        )
        fig.update_layout(template="plotly_dark", hovermode="x unified", legend_title="Mode")
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.line_chart(df_perf.set_index("hour"))

st.markdown("---")

# ── Model Benchmark Summary ───────────────────────────────────────────────────
st.subheader("🏆 ML Model Benchmark Summary")
model_metrics = BackendClient.get_model_comparison()
if model_metrics:
    df_models = pd.DataFrame(model_metrics)
    # Highlight best values
    try:
        styled = (
            df_models.style
            .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#155724", props="color:white")
            .highlight_max(subset=["R2"], color="#155724", props="color:white")
            .format({
                "MAE": "{:.2f}",
                "RMSE": "{:.2f}",
                "R2": "{:.4f}",
                "MAPE": "{:.2f}%",
                "AUC": "{:.4f}",
                "F1@0.5": "{:.4f}",
            }, na_rep="—")
        )
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(df_models, use_container_width=True)
    st.caption("Saved held-out evaluation metrics from `backend/data/outputs/model_metrics.json`.")
else:
    st.info("Model metrics unavailable — check `backend/data/outputs/model_metrics.json`.")

model_overview = BackendClient.get_models_overview()
if model_overview:
    st.subheader("🧩 Model Availability")
    models_df = pd.DataFrame(model_overview.get("models", []))
    if not models_df.empty:
        models_df["status"] = models_df.apply(
            lambda model: (
                "Ready for ETA inference"
                if model.get("ready_for_inference")
                else "Not available for ETA inference"
            ),
            axis=1,
        )
        st.dataframe(
            models_df[["name", "loaded", "inference_supported", "status"]],
            use_container_width=True,
        )

    status = model_overview.get("status", {})
    st.caption(
        "XGBoost checkpoint present: "
        f"{'yes' if status.get('xgboost_checkpoint_available') else 'no'}; "
        f"loaded for inference: {'yes' if status.get('xgboost_loaded') else 'no'}."
    )
    if not status.get("processed_dataset_available"):
        st.warning("The processed dataset is missing from `backend/data/outputs/processed_data.parquet`.")
    if not status.get("eta_inference_available"):
        st.warning(
            "Live ETA inference is unavailable because the XGBoost model and its categorical mappings "
            "are not both ready. Saved held-out predictions are displayed separately below."
        )
        if status.get("xgboost_load_error"):
            st.caption(f"XGBoost load status: {status['xgboost_load_error']}")

predictions = BackendClient.get_test_predictions(limit=10)
if predictions:
    st.markdown("---")
    st.subheader("🔮 Saved Model Predictions — Held-Out Test Set")
    st.caption(
        "These predictions are loaded from `backend/data/outputs/test_predictions.parquet`; "
        "they are not generated live by the dashboard."
    )
    predictions_df = pd.DataFrame(predictions).rename(columns={
        "eta_minutes": "Actual ETA (min)",
        "eta_pred": "Predicted ETA (min)",
        "delay_prob": "Delay probability",
        "risk": "Saved risk label",
    })
    display_columns = [
        "trip_uuid", "source_name", "destination_name", "route_type",
        "Actual ETA (min)", "Predicted ETA (min)", "Delay probability", "Saved risk label",
    ]
    st.dataframe(predictions_df[display_columns], use_container_width=True, hide_index=True)

    