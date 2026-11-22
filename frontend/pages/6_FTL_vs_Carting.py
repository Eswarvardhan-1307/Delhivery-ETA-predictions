import sys
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="FTL vs Carting Analysis", page_icon="🚚", layout="wide")
inject_css()

st.title("🚚 FTL vs Carting Operational Comparative Analysis")
st.markdown(
    "Investigates delivery duration and delay ratio disparities between **Full Truckload (FTL)** "
    "and multi-stop **Carting** routing using the supplied processed trip data."
)

data = BackendClient.get_ftl_vs_carting()

if not data:
    st.warning("⚠️ Route analysis data unavailable. Ensure the backend is running.")
    st.stop()

summary = data.get("summary", {})
carting = summary.get("Carting", {})
ftl = summary.get("FTL", {})
trip_count = sum(mode.get("trips", 0) for mode in summary.values())
st.caption(f"Aggregated from {trip_count:,} trips in `{data.get('data_source', 'the processed output')}`.")

# ── Key Metrics ───────────────────────────────────────────────────────────────
st.subheader("📌 Key Mode Performance Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Carting Trips",
    f"{carting.get('trips', 0):,}",
    delta=f"Mean delay ratio: {carting.get('mean_ratio', 0):.2f}×",
    delta_color="inverse"
)
c2.metric(
    "FTL Trips",
    f"{ftl.get('trips', 0):,}",
    delta=f"Mean delay ratio: {ftl.get('mean_ratio', 0):.2f}×",
    delta_color="off"
)
c3.metric(
    "Observed Mean Delay-Ratio Difference",
    f"{carting.get('mean_ratio', 0) - ftl.get('mean_ratio', 0):+.2f}×",
    help="Carting mean delay ratio minus FTL mean delay ratio, computed from the processed trips."
)
c4.metric(
    "Trips Analyzed",
    f"{trip_count:,}",
)

st.markdown("---")

# ── Mode Summary Table ────────────────────────────────────────────────────────
st.subheader("📊 Aggregated Summary by Route Mode")
summary_df = pd.DataFrame({
    "Metric": ["Trips", "Avg Distance (km)", "Avg Legs", "Avg ETA (min)", "Avg Delay (min)", "Mean Delay Ratio", "Median Delay Ratio", "Delayed Rate"],
    "Carting": [
        f"{carting.get('trips', 0):,}",
        f"{carting.get('avg_dist_km', 0):.1f}",
        f"{carting.get('avg_legs', 0):.2f}",
        f"{carting.get('avg_eta_min', 0):.1f}",
        f"{carting.get('avg_delay_min', 0):.1f}",
        f"{carting.get('mean_ratio', 0):.2f}×",
        f"{carting.get('median_ratio', 0):.2f}×",
        f"{carting.get('delayed_rate', 0)*100:.1f}%",
    ],
    "FTL": [
        f"{ftl.get('trips', 0):,}",
        f"{ftl.get('avg_dist_km', 0):.1f}",
        f"{ftl.get('avg_legs', 0):.2f}",
        f"{ftl.get('avg_eta_min', 0):.1f}",
        f"{ftl.get('avg_delay_min', 0):.1f}",
        f"{ftl.get('mean_ratio', 0):.2f}×",
        f"{ftl.get('median_ratio', 0):.2f}×",
        f"{ftl.get('delayed_rate', 0)*100:.1f}%",
    ],
})
st.dataframe(summary_df.set_index("Metric"), use_container_width=True)

st.markdown("---")

# ── Charts ────────────────────────────────────────────────────────────────────
samples = data.get("samples", [])
if samples:
    df_samples = pd.DataFrame(samples)
    st.caption(f"Charts use an observed sample of {len(df_samples):,} trip rows (not synthetic samples).")

    tab1, tab2, tab3 = st.tabs([
        "📦 Delay Ratio Distribution",
        "📏 Actual Time vs Distance",
        "🕐 Hour-of-Day Analysis"
    ])

    with tab1:
        st.subheader("Empirical Delay Ratio Distribution by Route Mode")
        try:
            import plotly.express as px
            fig1 = px.box(
                df_samples,
                x="route_type",
                y="delay_ratio",
                color="route_type",
                points="all",
                labels={"route_type": "Route Type", "delay_ratio": "Delay Ratio (Actual / OSRM)"},
                title="Carting vs FTL Delay Ratio Distribution (Empirical)",
                template="plotly_dark",
                color_discrete_map={"Carting": "#e74c3c", "FTL": "#2ecc71"},
            )
            st.plotly_chart(fig1, use_container_width=True)
        except Exception:
            st.dataframe(df_samples.groupby("route_type")["delay_ratio"].describe())

    with tab2:
        st.subheader("Actual Travel Time vs OSRM Distance")
        try:
            import plotly.express as px
            fig2 = px.scatter(
                df_samples,
                x="trip_osrm_distance",
                y="trip_actual_time",
                color="route_type",
                size="delay_ratio",
                hover_data=["trip_osrm_time", "delay_ratio"],
                labels={
                    "trip_osrm_distance": "OSRM Distance (km)",
                    "trip_actual_time": "Actual Duration (min)",
                },
                title="Transit Time Scaling Across Distance Buckets",
                template="plotly_dark",
                color_discrete_map={"Carting": "#e74c3c", "FTL": "#2ecc71"},
            )
            st.plotly_chart(fig2, use_container_width=True)
        except Exception:
            st.dataframe(df_samples)

    with tab3:
        st.subheader("Delay Ratio by Hour of Day")
        try:
            import plotly.express as px
            fig3 = px.scatter(
                df_samples,
                x="hour",
                y="delay_ratio",
                color="route_type",
                size="delay_ratio",
                labels={
                    "hour": "Departure Hour",
                    "delay_ratio": "Delay Ratio",
                },
                title="Time-of-Day Impact on Delay Ratio",
                template="plotly_dark",
                color_discrete_map={"Carting": "#e74c3c", "FTL": "#2ecc71"},
            )
            st.plotly_chart(fig3, use_container_width=True)
        except Exception:
            st.dataframe(df_samples[["hour", "route_type", "delay_ratio"]])

st.markdown("---")
st.subheader("💡 Key Operational Findings")
if carting and ftl:
    st.write(
        f"Observed average delay ratios are {carting['mean_ratio']:.2f}× for Carting "
        f"and {ftl['mean_ratio']:.2f}× for FTL. These are unadjusted descriptive "
        "statistics from the attached processed dataset."
    )
