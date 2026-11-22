import sys
import json
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="Operations Report", page_icon="📑", layout="wide")
inject_css()

st.title("📑 Network Operations & Interventions Report")
st.markdown(
    "Attached operations memo, bottleneck outputs, and precomputed intervention results."
)

report = BackendClient.get_operations_report()

if not report:
    st.warning("⚠️ Report service unavailable. Ensure backend is running.")
    st.stop()

st.info(report.get("data_provenance", "Report data provenance is not available."))

# ── Report Header ─────────────────────────────────────────────────────────────
col_id, col_ts = st.columns([2, 1])
with col_id:
    st.subheader(f"📋 Report ID: {report.get('report_id', 'OPS-REPORT')}")
with col_ts:
    st.caption(f"Generated: {report.get('generated_at', 'N/A')}")

scope = report.get("scope", {})
s1, s2, s3, s4 = st.columns(4)
s1.metric("Monitored Shipments", f"{scope.get('total_trips_monitored', 0):,}")
s2.metric("Evaluated Hubs", f"{scope.get('total_hubs_evaluated', 0):,}")
s3.metric("Transit Corridors", f"{scope.get('corridors_analyzed', 0):,}")
s4.metric("Current SLA Breach Rate", scope.get("current_sla_breach_rate", "N/A"))

st.markdown("---")

# ── Executive Summary ─────────────────────────────────────────────────────────
st.subheader("📋 Executive Summary")
st.markdown(report.get("executive_summary", "No summary available."))

st.markdown("---")

# ── Bottlenecks and Corridors ─────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.subheader("🏛️ Primary Bottleneck Hubs")
    top_hubs = report.get("top_bottlenecks", [])
    if top_hubs:
        df_hubs = pd.DataFrame(top_hubs)
        display_cols = [c for c in ["hub_id", "name", "throughput", "avg_delay_ratio", "bottleneck_score"] if c in df_hubs.columns]
        st.dataframe(df_hubs[display_cols], use_container_width=True)

        try:
            import plotly.express as px
            fig_h = px.bar(
                df_hubs,
                x="bottleneck_score",
                y="name",
                orientation="h",
                title="Bottleneck Score by Hub",
                template="plotly_dark",
                color="avg_delay_ratio",
                color_continuous_scale="Reds"
            )
            fig_h.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
            st.plotly_chart(fig_h, use_container_width=True)
        except Exception:
            pass

with col2:
    st.subheader("🛣️ Primary Delayed Corridors")
    top_corr = report.get("top_corridors", [])
    if top_corr:
        df_corr = pd.DataFrame(top_corr)
        display_cols = [c for c in ["source", "destination", "n_trips", "mean_delay", "mean_ratio", "delay_burden"] if c in df_corr.columns]
        st.dataframe(df_corr[display_cols], use_container_width=True)

        try:
            import plotly.express as px
            df_corr["lane"] = df_corr["source"].str[:8] + " ➔ " + df_corr["destination"].str[:8]
            fig_c = px.bar(
                df_corr,
                x="delay_burden",
                y="lane",
                orientation="h",
                title="Delay Burden by Corridor",
                template="plotly_dark",
                color="mean_ratio",
                color_continuous_scale="Oranges"
            )
            fig_c.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)
        except Exception:
            pass

st.markdown("---")

# ── Interventions ─────────────────────────────────────────────────────────────
st.subheader("🎯 Saved Intervention Results")
interventions = report.get("suggested_interventions", [])
if interventions:
    intervention_df = pd.DataFrame(interventions).rename(columns={
        "intervention": "Intervention",
        "rate": "Rate",
        "minutes_saved": "Minutes saved",
        "ms_lo": "Minutes saved (lower bound)",
        "ms_hi": "Minutes saved (upper bound)",
        "per_trip_min": "Minutes saved per trip",
        "delayed_pp_drop": "Delayed-trip reduction (pp)",
        "pp_lo": "Reduction lower bound (pp)",
        "pp_hi": "Reduction upper bound (pp)",
        "legs_targeted": "Legs targeted",
    })
    st.dataframe(intervention_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(report.get("disclaimer", ""))

# ── Export ────────────────────────────────────────────────────────────────────
st.markdown("---")
col_dl1, col_dl2 = st.columns(2)
with col_dl1:
    report_json = json.dumps(report, indent=2)
    st.download_button(
        label="📥 Download JSON Operations Report",
        data=report_json,
        file_name="delhivery_operations_report.json",
        mime="application/json",
        use_container_width=True,
    )
with col_dl2:
    # CSV export of bottleneck hubs
    if top_hubs:
        csv_data = pd.DataFrame(top_hubs).to_csv(index=False)
        st.download_button(
            label="📊 Download Bottleneck Hubs CSV",
            data=csv_data,
            file_name="bottleneck_hubs.csv",
            mime="text/csv",
            use_container_width=True,
        )
