"""The dashboard.

uv run streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import streamlit as st

# A hosted demo installs only the requirements, not this project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shared import settings  # noqa: E402

st.set_page_config(
    page_title="Discount decision engine", page_icon=":material/sell:", layout="wide"
)

page = st.navigation(
    [
        st.Page(
            "app_pages/plan.py",
            title="Plan",
            icon=":material/checklist:",
            help="The voucher plan for your budget, its expected profit, approval and export.",
        ),
        st.Page(
            "app_pages/compare.py",
            title="Compare",
            icon=":material/compare_arrows:",
            help="The plan beside four simple alternatives.",
        ),
        st.Page(
            "app_pages/why.py",
            title="Why",
            icon=":material/help:",
            help="Who receives which voucher, and why some customers receive nothing.",
        ),
        st.Page(
            "app_pages/test_design.py",
            title="Test design",
            icon=":material/science:",
            help="How many customers a live A/B test needs.",
        ),
    ],
    position="top",
)
st.session_state["request"] = settings()
st.badge("Simulated data", icon=":material/labs:", color="orange")
page.run()
