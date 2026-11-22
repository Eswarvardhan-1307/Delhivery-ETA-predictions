import sys
from pathlib import Path

_FRONTEND = Path(__file__).resolve().parent.parent
if str(_FRONTEND) not in sys.path:
    sys.path.insert(0, str(_FRONTEND))

import pandas as pd
import streamlit as st

from api_client.client import BackendClient
from components.styles import inject_css

st.set_page_config(page_title="Saved Intervention Results", page_icon="🔮", layout="wide")
inject_css()

st.title("🔮 Saved Intervention Model Outputs")
st.markdown(
    "This page displays the intervention results supplied with the project. "
    "It does not create hub-specific or alternative-route estimates."
)

results = BackendClient.get_intervention_results()
if not results:
    st.warning(
        "Saved intervention results are unavailable. Check that "
        "`backend/data/outputs/intervention_simulation.csv` exists and the backend is running."
    )
    st.stop()

frame = pd.DataFrame(results)
st.caption(
    "Source: `backend/data/outputs/intervention_simulation.csv`. "
    "Each row is a precomputed model result."
)
st.dataframe(
    frame.style.format({
        "rate": "{:.0%}",
        "minutes_saved": "{:,.1f}",
        "ms_lo": "{:,.1f}",
        "ms_hi": "{:,.1f}",
        "per_trip_min": "{:.2f}",
        "delayed_pp_drop": "{:.2f}",
    }),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")
st.info(
    "Hub-specific interventions and alternative-route predictions are not provided "
    "in the attached outputs, so those estimates are disabled rather than approximated."
)
