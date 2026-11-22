import sys
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="ETA Prediction", page_icon="⏱️", layout="wide")
inject_css()

st.title("⏱️ Live ETA Prediction Engine")
st.markdown(
    "Estimate shipment arrival times using the trained graph model and supplied network outputs. "
    "Actual travel time is never an input."
)

model_overview = BackendClient.get_models_overview()
if not model_overview:
    st.error("Could not read model availability from the backend. Check the backend terminal and refresh this page.")
    st.stop()

available_models = {
    model["id"]: model
    for model in model_overview.get("models", [])
    if model.get("ready_for_inference")
}
if not available_models:
    status = model_overview.get("status", {})
    if not status.get("graphsage_checkpoint_loaded"):
        st.error("The supplied GraphSAGE model checkpoint could not be loaded.")
    else:
        st.warning(
            "The GraphSAGE checkpoint loaded, but its graph inputs are unavailable. "
            "Check the backend model-loading logs and supplied files under "
            "`backend/data/outputs`."
        )
    st.stop()

# ── Hub Options ──────────────────────────────────────────────────────────────
hubs = BackendClient.get_graph_hubs(limit=50) or []
hub_dict = {hub["hub_id"]: hub["name"] for hub in hubs}
hubs_list = list(hub_dict.items())
if not hubs_list:
    st.error("No hub records are available from the supplied model outputs.")
    st.stop()

def hub_features(name: str) -> dict[str, str]:
    state = name.rsplit(" (", 1)[-1].rstrip(")") if " (" in name else "UNK"
    city = name.split("_", 1)[0]
    return {"state": state, "city": city}

hub_feature_map = {hub_id: hub_features(name) for hub_id, name in hubs_list}

MODEL_OPTIONS = {
    available_models["graphsage"]["name"]: "graphsage",
}

# ── Prediction Form ───────────────────────────────────────────────────────────
with st.form("eta_form"):
    st.subheader("🚀 Shipment Dispatch Configuration")

    col1, col2 = st.columns(2)
    with col1:
        src_choice = st.selectbox(
            "Origin Hub (Source Center)",
            options=[h[0] for h in hubs_list],
            format_func=lambda x: hub_dict.get(x, x),
            index=0
        )
    with col2:
        dst_choice = st.selectbox(
            "Destination Hub (Destination Center)",
            options=[h[0] for h in hubs_list],
            format_func=lambda x: hub_dict.get(x, x),
            index=1
        )

    col3, col4, col5 = st.columns(3)
    with col3:
        osrm_time = st.number_input(
            "OSRM Estimated Time (min)", min_value=5.0, max_value=5000.0, value=180.0, step=10.0,
            help="Planned routing time from OSRM (Open Source Routing Machine)."
        )
    with col4:
        osrm_dist = st.number_input(
            "OSRM Distance (km)", min_value=5.0, max_value=5000.0, value=250.0, step=10.0
        )
    with col5:
        route_type = st.selectbox("Route Mode", ["Carting", "FTL"])

    col6, col7, col8 = st.columns(3)
    with col6:
        hour = st.slider("Departure Hour (0–23)", min_value=0, max_value=23, value=11,
                         help="Peak congestion: 10:00–12:00 hours.")
    with col7:
        dayofweek = st.selectbox(
            "Day of Week",
            options=list(range(7)),
            format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x],
            index=2
        )
    with col8:
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda x: ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][x-1],
            index=8
        )

    col9, col10, col11 = st.columns(3)
    with col9:
        n_legs = st.number_input("Number of Legs", min_value=1, max_value=10, value=2,
                                 help="How many origin→destination segments in this trip.")
    with col10:
        n_segments = st.number_input("Number of Segments", min_value=1, max_value=50, value=4)
    with col11:
        model_label = st.selectbox(
            "Model Architecture",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
        )

    submitted = st.form_submit_button("🚀 Run Live Inference", use_container_width=True)

# ── Prediction Result ─────────────────────────────────────────────────────────
if submitted:
    if src_choice == dst_choice:
        st.error("⚠️ Source and destination cannot be the same hub.")
    else:
        payload = {
            "source_center": src_choice,
            "destination_center": dst_choice,
            "src_state": hub_feature_map[src_choice]["state"],
            "dst_state": hub_feature_map[dst_choice]["state"],
            "src_city": hub_feature_map[src_choice]["city"],
            "dst_city": hub_feature_map[dst_choice]["city"],
            "trip_osrm_time": float(osrm_time),
            "trip_osrm_distance": float(osrm_dist),
            "route_type": route_type,
            "hour": int(hour),
            "dayofweek": int(dayofweek),
            "month": int(month),
            "n_legs": int(n_legs),
            "n_segments": int(n_segments),
            "model": MODEL_OPTIONS[model_label],
        }

        with st.spinner("Invoking inference service…"):
            res = BackendClient.predict_eta(payload)

        if res:
            st.success(f"✅ Inference complete — model: **{res['model_used']}**")
            st.markdown("---")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Actual ETA", f"{res['predicted_eta_minutes']:.1f} min")
            m2.metric("OSRM Planned Reference", f"{res['osrm_reference_minutes']:.1f} min")
            m3.metric(
                "Estimated Delay",
                f"{res['estimated_delay_minutes']:+.1f} min",
                delta_color="inverse"
            )
            if res.get("delay_ratio") is not None:
                m4.metric("Graph-Predicted Delay Ratio", f"{res['delay_ratio']:.2f}×")
            elif res.get("delay_probability") is not None:
                m4.metric(
                    "Delay Probability",
                    f"{res['delay_probability'] * 100:.1f}%",
                    delta=(
                        "Classifier: Delayed"
                        if res.get("is_delayed")
                        else "Classifier: Not delayed"
                    ),
                    delta_color="inverse" if res.get("is_delayed") else "normal",
                )

            p10 = res.get("eta_p10_minutes")
            p90 = res.get("eta_p90_minutes")
            if p10 is not None and p90 is not None:
                st.info(f"Model-provided ETA interval: {p10:.1f}–{p90:.1f} minutes.")

            if res.get("delay_probability") is not None:
                try:
                    import plotly.graph_objects as go
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=res["delay_probability"] * 100,
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": f"Model Delay Probability (%)<br><sub>{res['model_used']}</sub>"},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1},
                            "bar": {"color": "#e74c3c" if res.get("is_delayed") else "#2ecc71"},
                        },
                    ))
                    fig.update_layout(template="plotly_dark", height=320)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.caption(f"Gauge chart unavailable: {e}")

            # Details expander
            with st.expander("🔍 Prediction Details"):
                st.json(res)
        else:
            st.error(
                "❌ Failed to get prediction from backend. "
                "Ensure the FastAPI backend is running: `uvicorn backend.main:app --reload`"
            )
