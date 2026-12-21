"""Single-page NeuroLens workspace containing every analysis tool."""
from __future__ import annotations

import streamlit as st

from pages import alert_center, drift_monitor, embedding_explorer, logprob_analyzer, mmd_analyzer
from pages import output_gate, perplexity_analyzer, psi_analyzer, rag_explorer


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">NeuroLens AI workspace</h1>', unsafe_allow_html=True)
    st.caption(
        "All monitoring, explainability, retrieval, and output-quality tools are available on this single page. "
        "Scroll through the sections below; every calculation uses the active datasets and updates dynamically."
    )

    sections = [
        ("Input drift monitor", drift_monitor.render),
        ("PSI category calculations", psi_analyzer.render),
        ("Embedding explorer", embedding_explorer.render),
        ("MMD embedding calculations", mmd_analyzer.render),
        ("Logprob analyzer", logprob_analyzer.render),
        ("Perplexity analyzer", perplexity_analyzer.render),
        ("Output gate", output_gate.render),
        # ("Alert center", alert_center.render),  # hidden from the workspace; code kept in pages/alert_center.py
        # ("RAG explorer", rag_explorer.render),  # hidden from the workspace; code kept in pages/rag_explorer.py
    ]

    for index, (title, render_section) in enumerate(sections):
        st.markdown(f"<div id=\"workspace-section-{index}\"></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"## {title}")
            render_section()
        if index < len(sections) - 1:
            st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)
