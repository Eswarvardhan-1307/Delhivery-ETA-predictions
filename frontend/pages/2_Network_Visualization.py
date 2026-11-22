import sys
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="Network Visualization", page_icon="🌐", layout="wide")
inject_css()

st.title("🌐 Directed Logistics Network Graph")
st.markdown(
    "Interactive representation of the logistics network: **nodes** = hubs, "
    "**edges** = active transport corridors. Edge thickness ∝ shipment volume."
)

# Sidebar filter
with st.sidebar:
    st.subheader("🔧 Graph Filters")
    limit_nodes = st.slider("Max Display Hubs", min_value=10, max_value=25, value=25, step=5)

with st.spinner("Generating network topology…"):
    graph_data = BackendClient.get_network_graph(limit=limit_nodes)

if graph_data and "html_content" in graph_data:
    st.info(
        f"Displaying **{graph_data.get('total_nodes', 0)}** supplied bottleneck hubs and "
        f"**{graph_data.get('total_edges', 0)}** supplied corridors. "
        "Red nodes = high-priority bottlenecks. Edge colour intensity = delay severity."
    )
    components.html(graph_data["html_content"], height=760, scrolling=False)
else:
    st.warning("⚠️ Graph service unavailable. Ensure backend is running (`uvicorn backend.main:app --reload`).")

st.markdown("---")
tab1, tab2 = st.tabs(["🏛️ Logistics Hub Registry", "🛣️ Transit Corridors"])

with tab1:
    hubs = BackendClient.get_graph_hubs(limit=100)
    if hubs:
        df_hubs = pd.DataFrame(hubs)
        # Only show columns that exist
        cols = [c for c in ["hub_id", "name", "state", "throughput", "avg_delay_ratio", "delay_burden", "bottleneck_score"] if c in df_hubs.columns]
        st.subheader(f"Supplied Bottleneck Hubs ({len(df_hubs)} shown)")
        st.dataframe(df_hubs[cols], use_container_width=True)
    else:
        st.info("No hub data available — backend may be starting up.")

with tab2:
    corridors = BackendClient.get_graph_corridors(limit=100)
    if corridors:
        df_corridors = pd.DataFrame(corridors)
        cols = [c for c in ["source", "destination", "src_name", "dst_name", "n_trips", "mean_dist", "mean_delay", "mean_ratio", "delay_burden"] if c in df_corridors.columns]
        st.subheader(f"Active Transit Corridors ({len(df_corridors)} shown)")
        st.dataframe(df_corridors[cols], use_container_width=True)
    else:
        st.info("No corridor data available.")
