import sys
from pathlib import Path
_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import streamlit as st
import pandas as pd

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="Bottleneck Analysis", page_icon="🚦", layout="wide")
inject_css()

st.title("🚦 Network Bottleneck & Congestion Analysis")
st.markdown(
    "Identifies systemic delay accumulation points using **Betweenness Centrality**, "
    "composite bottleneck scores, and corridor delay burden analysis."
)

tab1, tab2, tab3 = st.tabs([
    "🏛️ Top Bottleneck Hubs",
    "🛣️ Most Delayed Corridors",
    "📊 Centrality Analysis"
])

# ── Tab 1 — Bottleneck Hubs ───────────────────────────────────────────────────
with tab1:
    hubs = BackendClient.get_top_bottlenecks(limit=10)
    if hubs:
        df_hubs = pd.DataFrame(hubs)
        st.subheader("Top Congested Hubs by Priority Score")
        st.caption("Score = composite of betweenness centrality, throughput, and avg delay ratio.")

        try:
            import plotly.express as px
            fig = px.bar(
                df_hubs,
                x="bottleneck_score",
                y="name",
                orientation="h",
                color="avg_delay_ratio",
                labels={
                    "bottleneck_score": "Composite Bottleneck Score",
                    "name": "Logistics Hub",
                    "avg_delay_ratio": "Avg Delay Ratio"
                },
                title="Hub Congestion Priority Index",
                color_continuous_scale="Reds",
                template="plotly_dark"
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.bar_chart(df_hubs.set_index("name")["bottleneck_score"])

        display_cols = [c for c in ["hub_id", "name", "state", "throughput", "avg_delay_ratio", "delay_burden", "betweenness", "bottleneck_score"] if c in df_hubs.columns]
        st.dataframe(df_hubs[display_cols], use_container_width=True)
    else:
        st.warning("No bottleneck data — ensure backend is running.")

# ── Tab 2 — Delayed Corridors ─────────────────────────────────────────────────
with tab2:
    corridors = BackendClient.get_delayed_corridors(limit=15)
    if corridors:
        df_corridors = pd.DataFrame(corridors)
        df_corridors["lane"] = (
            df_corridors["src_name"].str.partition(" (")[0] + " ➔ " +
            df_corridors["dst_name"].str.partition(" (")[0]
        )
        st.subheader("Top Delayed Corridors (Cumulative Delay-Minutes)")

        try:
            import plotly.express as px
            fig2 = px.bar(
                df_corridors,
                x="delay_burden",
                y="lane",
                orientation="h",
                color="mean_ratio",
                labels={
                    "delay_burden": "Total Delay Burden (minutes)",
                    "lane": "Corridor",
                    "mean_ratio": "Avg Delay Ratio"
                },
                title="Delay Burden by Transit Corridor",
                color_continuous_scale="Oranges",
                template="plotly_dark"
            )
            fig2.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig2, use_container_width=True)
        except Exception:
            st.bar_chart(df_corridors.set_index("lane")["delay_burden"])

        display_cols = [c for c in ["source", "destination", "lane", "n_trips", "mean_dist", "mean_delay", "mean_ratio", "delay_burden"] if c in df_corridors.columns]
        st.dataframe(df_corridors[display_cols], use_container_width=True)
    else:
        st.warning("No corridor data available.")

# ── Tab 3 — Centrality Analysis ───────────────────────────────────────────────
with tab3:
    centrality_data = BackendClient.get_centrality()
    if centrality_data:
        df_cent = pd.DataFrame(centrality_data)
        st.subheader("Betweenness Centrality vs. Delay Ratio")
        st.caption("Bubble size = total delay burden. High centrality + high delay = maximum operational risk.")

        try:
            import plotly.express as px
            fig3 = px.scatter(
                df_cent,
                x="betweenness",
                y="delay_ratio",
                size="delay_burden",
                hover_name="name",
                color="bottleneck_score",
                labels={
                    "betweenness": "Betweenness Centrality",
                    "delay_ratio": "Average Delay Ratio"
                },
                title="Hub Strategic Vulnerability Plot",
                template="plotly_dark",
                color_continuous_scale="Reds"
            )
            st.plotly_chart(fig3, use_container_width=True)
        except Exception:
            st.dataframe(df_cent, use_container_width=True)

        st.markdown("""
**Interpretation:**
- **High centrality + high delay** → maximum operational risk (top-right quadrant)
- **Low centrality + high delay** → localised disruption, lower network impact
- **High centrality + low delay** → strategic hub operating efficiently — maintain
        """)
    else:
        st.info("Centrality data unavailable.")
