"""
FILE:      pages/output_gate.py
PURPOSE:   Runs a real user query through the full LangGraph workflow
           (supervisor -> agent(s) -> output gate) and shows the entire
           decision end-to-end: which workflow was chosen, every signal
           computed, the composite quality_score, and the final PASS /
           FLAG / BLOCK verdict with its reasons -- plus a live-colored
           3D pipeline diagram of exactly which nodes ran (spec sections
           23 and 31 together).
INPUT:     A user-typed query.
PROCESSING: graph/graph_builder.run_query() -- the same entry point used
           internally, so this page exercises the real graph, not a
           simplified re-implementation.
OUTPUT:    Streamlit UI: workflow badge, signal cards, quality donut,
           gate reasons, live pipeline diagram.
WHO CALLS IT: app.py.
WHAT IT CALLS: graph/graph_builder.py, database/repository.py,
              visualization/charts.py, visualization/pipeline_3d.py.
"""
from __future__ import annotations

import streamlit as st

from database import repository
from graph.graph_builder import run_query
from visualization.charts import quality_donut, status_badge
from visualization.pipeline_3d import build_pipeline_figure

_WORKFLOW_NODES = {
    "INPUT_ANALYSIS": ["USER", "STREAMLIT", "LANGGRAPH", "SUPERVISOR", "INPUT AGENT", "PSI", "MMD", "EMBEDDINGS", "OUTPUT GATE", "DATABASE"],
    "RAG": ["USER", "STREAMLIT", "LANGGRAPH", "SUPERVISOR", "RAG AGENT", "EMBEDDINGS", "FAISS", "LLM", "OUTPUT GATE", "DATABASE"],
    "OUTPUT_ANALYSIS": ["USER", "STREAMLIT", "LANGGRAPH", "SUPERVISOR", "OUTPUT AGENT", "LLM", "PERPLEXITY", "OUTPUT GATE", "DATABASE"],
    "FULL_ANALYSIS": list(dict.fromkeys(
        ["USER", "STREAMLIT", "LANGGRAPH", "SUPERVISOR", "INPUT AGENT", "PSI", "MMD", "EMBEDDINGS",
         "RAG AGENT", "FAISS", "LLM", "OUTPUT AGENT", "PERPLEXITY", "OUTPUT GATE", "DATABASE"]
    )),
}
_DECISION_TO_STATE = {"PASS": "SUCCESS", "FLAG": "WARNING", "BLOCK": "ERROR"}


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🚦 Output Gate</h1>', unsafe_allow_html=True)
    st.caption("Runs a query through the real LangGraph workflow end-to-end and shows exactly why the gate decided what it decided.")

    with st.expander("📖 Decision logic", expanded=False):
        st.markdown(
            "The gate combines signals from drift, embedding quality, and output predictability. In simple terms: "
            "if a signal crosses a blocking threshold, it blocks the answer; if it crosses a warning threshold, it flags it; otherwise it passes."
        )
        st.markdown(
            "**Symbol guide:** `PSI` = category-distribution shift; `MMD` = embedding-space drift; `perplexity` = output predictability; "
            "`quality_score` = combined score used for the final PASS/FLAG/BLOCK decision. The gate checks thresholds for each metric and then combines those reasons into the final verdict."
        )

    query = st.text_input("Query", "Give me a full health check of the system, including drift and output quality.")

    if st.button("▶ Run through the pipeline", type="primary"):
        request_id = repository.create_request(user_query=query, input_length=len(query), source="current")
        with st.spinner("Routing through supervisor -> agents -> output gate..."):
            try:
                state = run_query(query, request_id=request_id)
            except Exception as exc:
                st.error(f"The pipeline raised an unexpected error: {exc}")
                return

        workflow = state.get("workflow", "UNKNOWN")
        decision = state.get("gate_decision", "PASS")
        st.markdown(f"**Workflow chosen:** `{workflow}`   ·   **Decision:** {status_badge(decision, decision.lower())}", unsafe_allow_html=True)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.plotly_chart(quality_donut(state.get("quality_score", 1.0), decision), width="stretch")
        with col2:
            st.markdown("**Signals computed this run:**")
            signal_lines = []
            if state.get("psi_score") is not None:
                signal_lines.append(f"- PSI: `{state['psi_score']:.4f}`")
            if state.get("mmd_score") is not None:
                signal_lines.append(f"- MMD: `{state['mmd_score']:.4f}`")
            if state.get("perplexity") is not None:
                signal_lines.append(f"- Perplexity: `{state['perplexity']:.4f}`")
            if state.get("cosine_similarity") is not None:
                signal_lines.append(f"- Cosine similarity (ref vs. current centroid): `{state['cosine_similarity']:.4f}`")
            if state.get("euclidean_distance") is not None:
                signal_lines.append(f"- Euclidean distance (ref vs. current centroid): `{state['euclidean_distance']:.4f}`")
            st.markdown("\n".join(signal_lines) or "_(no drift/quality signals for this workflow — e.g. a pure RAG lookup)_")

        st.markdown("**Gate reasons:**")
        for reason in state.get("gate_reasons", []):
            st.markdown(f"- {reason}")

        if state.get("generated_output"):
            st.markdown("---")
            st.subheader("💬 Final response")
            st.markdown(state["final_response"])

        st.markdown("---")
        st.subheader("🧭 Live pipeline")
        node_states = {name: "SUCCESS" for name in _WORKFLOW_NODES.get(workflow, [])}
        node_states["OUTPUT GATE"] = _DECISION_TO_STATE.get(decision, "SUCCESS")
        st.plotly_chart(build_pipeline_figure(node_states, title=f"Pipeline run — {workflow}"), width="stretch")

        if state.get("alerts"):
            st.warning(f"🔔 {len(state['alerts'])} alert(s) were raised during this run — see the Alert Center.")
    else:
        st.info("Try queries like *\"Explain how the RAG retrieval pipeline works\"* (routes to RAG), "
                 "*\"Has our input distribution drifted?\"* (routes to Input Analysis), or "
                 "*\"Give me a full health check\"* (routes to Full Analysis).")
