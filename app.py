"""RAGForge - Research Intelligence Engine. Entry point:  uv run streamlit run app.py

Defines the sidebar navigation and the shared theme; each page lives in pages/ and only presents the existing RAG engine.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard import config
from dashboard.components.metric_cards import load_theme

ASSETS = Path(__file__).resolve().parent / "dashboard" / "assets"

st.set_page_config(page_title="RAGForge \u2014 Research Intelligence Engine", page_icon=str(ASSETS / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")

PAGES = [
    st.Page("pages/01_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/02_AI_Research_Assistant.py", title="AI Research Assistant", icon=":material/forum:", url_path="assistant"),
    st.Page("pages/03_Retrieval_Playground.py", title="Retrieval Playground", icon=":material/compare_arrows:", url_path="playground"),
    st.Page("pages/04_Evaluation_Lab.py", title="Evaluation Lab", icon=":material/analytics:", url_path="evaluation"),
    st.Page("pages/05_Knowledge_Explorer.py", title="Knowledge Explorer", icon=":material/travel_explore:", url_path="knowledge"),
    st.Page("pages/06_Pipeline_Architecture.py", title="Pipeline Architecture", icon=":material/account_tree:", url_path="architecture"),
]

st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
load_theme()
navigation = st.navigation(PAGES)
with st.sidebar:
    st.caption(config.TAGLINE)
    st.caption("Benchmark figures: " + config.EVAL_QUALIFIER)
navigation.run()
