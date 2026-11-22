import sys
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")
inject_css()

st.title("📊 Model Performance & Benchmarking")
st.markdown("Saved benchmark metrics from the supplied model output files.")

metrics = BackendClient.get_model_comparison()

if not metrics:
    st.warning("⚠️ Model comparison metrics unavailable. Ensure backend is running.")
    st.stop()

df_metrics = pd.DataFrame(metrics)

# ── Summary Table ─────────────────────────────────────────────────────────────
st.subheader("🏁 Performance Benchmark — All Models")
st.caption("Green highlight = best saved metric in that column; model availability is shown on the main dashboard.")

try:
    styled = (
        df_metrics.style
        .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#155724", props="color:white")
        .highlight_max(subset=["R2"], color="#155724", props="color:white")
        .format({
            "MAE": "{:.2f} min",
            "RMSE": "{:.2f} min",
            "R2": "{:.4f}",
            "MAPE": "{:.2f}%",
            "AUC": "{:.4f}",
            "F1@0.5": "{:.4f}",
        }, na_rep="—")
        .set_properties(**{"text-align": "right"})
    )
    st.dataframe(styled, use_container_width=True)
except Exception:
    st.dataframe(df_metrics, use_container_width=True)

st.markdown("---")

# ── MAE and R² side by side ───────────────────────────────────────────────────
col1, col2 = st.columns(2)
try:
    import plotly.express as px

    with col1:
        st.subheader("📉 Mean Absolute Error (minutes)")
        st.caption("Lower is better.")
        fig_mae = px.bar(
            df_metrics,
            x="Model",
            y="MAE",
            color="Model",
            text="MAE",
            title="ETA Prediction MAE by Model",
            template="plotly_dark",
        )
        fig_mae.update_traces(texttemplate="%{text:.1f} min", textposition="outside")
        fig_mae.update_layout(showlegend=False, xaxis_tickangle=-15)
        st.plotly_chart(fig_mae, use_container_width=True)

    with col2:
        st.subheader("🎯 Variance Explained (R²)")
        st.caption("Higher is better.")
        fig_r2 = px.bar(
            df_metrics,
            x="Model",
            y="R2",
            color="Model",
            text="R2",
            title="R² Coefficient of Determination",
            template="plotly_dark",
        )
        fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_r2.update_layout(showlegend=False, yaxis=dict(range=[0.5, 1.02]), xaxis_tickangle=-15)
        st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 RMSE Comparison")
    fig_rmse = px.bar(
        df_metrics,
        x="Model",
        y="RMSE",
        color="Model",
        text="RMSE",
        title="Root Mean Squared Error by Model",
        template="plotly_dark",
    )
    fig_rmse.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig_rmse.update_layout(showlegend=False, xaxis_tickangle=-15)
    st.plotly_chart(fig_rmse, use_container_width=True)

except Exception as e:
    st.info(f"Plotly not installed — showing basic charts. ({e})")
    st.bar_chart(df_metrics.set_index("Model")[["MAE", "RMSE"]])

st.caption("Values shown are the saved evaluation outputs; they are not a claim that every checkpoint is available for live inference.")
