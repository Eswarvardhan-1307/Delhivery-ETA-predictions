"""
Shared CSS and style helpers for the Streamlit frontend.
"""

GLOBAL_CSS = """
<style>
    /* Metric cards */
    .metric-card {
        background-color: #1e222d;
        padding: 18px 20px;
        border-radius: 10px;
        border-left: 5px solid #3498db;
        margin-bottom: 12px;
    }
    .metric-value {
        font-size: 26px;
        font-weight: bold;
        color: #ffffff;
    }
    .metric-label {
        font-size: 12px;
        color: #95a5a6;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }

    /* Status badges */
    .badge-green  { background:#27ae60; color:white; padding:4px 10px; border-radius:12px; font-size:12px; font-weight:bold; }
    .badge-red    { background:#c0392b; color:white; padding:4px 10px; border-radius:12px; font-size:12px; font-weight:bold; }
    .badge-orange { background:#e67e22; color:white; padding:4px 10px; border-radius:12px; font-size:12px; font-weight:bold; }

    /* Section dividers */
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #ecf0f1;
        border-bottom: 2px solid #3498db;
        padding-bottom: 6px;
        margin: 20px 0 12px 0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a1c24;
    }

    /* DataFrame styling */
    .dataframe tbody tr:hover { background-color: #2c3e50 !important; }

    /* Hide Streamlit default footer */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }

    /* Alert boxes */
    .info-box {
        background: #1a3a4f;
        border-left: 4px solid #3498db;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
        font-size: 14px;
    }
    .warn-box {
        background: #3d2b06;
        border-left: 4px solid #f39c12;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
        font-size: 14px;
    }
</style>
"""


def inject_css():
    """Call this at the top of each page to inject global CSS."""
    import streamlit as st
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def metric_card(label: str, value: str, color: str = "#3498db") -> str:
    """Returns HTML for a styled metric card."""
    return f"""
    <div class="metric-card" style="border-left-color: {color};">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>"""

