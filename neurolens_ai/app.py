"""
FILE:      app.py
PURPOSE:   The single Streamlit entry point for the entire application
           (spec's "MOST IMPORTANT FINAL INSTRUCTION": one Python +
           Streamlit app, not a separate frontend/backend). Owns page
           config, global CSS/animation injection, one-time DB
           initialization, and the unified workspace renderer.
INPUT:     None directly -- Streamlit re-runs this file on every user
           interaction; `st.session_state` carries the selected page and
           the cached LangGraph graph across re-runs.
PROCESSING: `init_db()` (idempotent, safe to call every re-run) -> inject
           global CSS -> render an animated header + live pipeline
           status strip -> import and call the unified workspace `render()`.
OUTPUT:    The rendered Streamlit UI.
WHO CALLS IT: `streamlit run app.py` (per README).
WHAT IT CALLS: database/database.py (init_db), visualization/charts.py,
              visualization/pipeline_3d.py, every module under pages/.
"""
from __future__ import annotations

import streamlit as st

import config
from database.database import init_db
from visualization.charts import inject_global_css, status_badge

st.set_page_config(page_title=config.APP_TITLE, page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

# --- one-time-per-process setup -------------------------------------------
try:
    init_db()
    _DB_ERROR = None
except Exception as exc:  # pragma: no cover - defensive, DB errors must never crash the whole app
    _DB_ERROR = str(exc)

inject_global_css()

st.markdown('<div class="nl-main-header"><div class="nl-title-gradient nl-brand-title">NeuroLens AI</div><div class="nl-brand-subtitle">Black Box AI Debugging & Distribution Monitoring</div></div>', unsafe_allow_html=True)
mode_badge = status_badge("LIVE MODE", "live") if (config.LLM_PROVIDER == "real" and config.LLM_API_KEY) else status_badge("DEMO MODE", "demo")
st.markdown(f"<div class=\"nl-status-strip\">LLM provider: {mode_badge} &nbsp; · &nbsp; Embedding model: {config.EMBEDDING_MODEL.split('/')[-1]}</div>", unsafe_allow_html=True)

if _DB_ERROR:
    st.error(f"⚠️ Database initialization failed: {_DB_ERROR}. The app will keep running, but pages that read/write "
              f"history may not work until this is resolved (check DATABASE_URL in your .env).")

try:
    from pages.workspace import render
    render()
except Exception as exc:  # pragma: no cover - last-resort guard so one broken page never takes down the whole app
    st.error(f"Something went wrong while rendering the workspace: {exc}")
    with st.expander("Technical details"):
        st.exception(exc)
