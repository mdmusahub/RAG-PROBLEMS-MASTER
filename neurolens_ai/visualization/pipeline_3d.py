"""
FILE:      visualization/pipeline_3d.py
PURPOSE:   The animated system pipeline diagram (spec section 31) showing
           every stage of a request's journey with zoom/hover and a live
           status color per node. Renders as a Plotly 2D scatter (not
           Scatter3d/WebGL) so it draws on every browser, including ones
           without WebGL support -- the same fallback this project already
           uses for the Embedding Explorer's PCA view.
INPUT:     A `node_states` dict mapping each of the 14 fixed pipeline node
           names to one of IDLE | PROCESSING | SUCCESS | WARNING | ERROR.
           Callers derive these states from real graph-execution outcomes
           -- e.g. a node is PROCESSING while its `graph/*.py` function is
           running, SUCCESS after it returns, WARNING/ERROR if the
           returned `state["alerts"]` or an exception says so. This module
           only renders whatever states it's given; it never invents them.
PROCESSING: A fixed, hand-authored 2D layout (spec's node list, roughly
           following the real data-flow shape: USER -> STREAMLIT ->
           LANGGRAPH -> SUPERVISOR -> the three agents -> their math/data
           dependencies -> OUTPUT GATE -> DATABASE) rendered as a Scatter
           node cloud plus Scatter line segments for edges.
OUTPUT:    A `plotly.graph_objects.Figure`.
WHO CALLS IT: pages/output_gate.py ("Live pipeline" section).
WHAT IT CALLS: nothing (leaf module, only plotly).
"""
from __future__ import annotations

import plotly.graph_objects as go

# Fixed 2D layout: (x, y). Roughly follows the real data flow so the
# picture reads top-to-bottom / left-to-right like the actual pipeline.
NODE_POSITIONS: dict[str, tuple[float, float]] = {
    "USER":          (0, 4),
    "STREAMLIT":     (0, 3),
    "LANGGRAPH":     (0, 2),
    "SUPERVISOR":    (0, 1),
    "INPUT AGENT":   (-2, 0),
    "RAG AGENT":     (0, 0),
    "OUTPUT AGENT":  (2, 0),
    "PSI":           (-3, -1),
    "MMD":           (-1.5, -1),
    "EMBEDDINGS":    (0, -1),
    "FAISS":         (1, -1),
    "LLM":           (2.5, -1),
    "PERPLEXITY":    (3.5, -1),
    "OUTPUT GATE":   (0, -2),
    "DATABASE":      (0, -3),
}

EDGES: list[tuple[str, str]] = [
    ("USER", "STREAMLIT"), ("STREAMLIT", "LANGGRAPH"), ("LANGGRAPH", "SUPERVISOR"),
    ("SUPERVISOR", "INPUT AGENT"), ("SUPERVISOR", "RAG AGENT"), ("SUPERVISOR", "OUTPUT AGENT"),
    ("INPUT AGENT", "PSI"), ("INPUT AGENT", "MMD"), ("INPUT AGENT", "EMBEDDINGS"),
    ("RAG AGENT", "EMBEDDINGS"), ("RAG AGENT", "FAISS"), ("RAG AGENT", "LLM"),
    ("OUTPUT AGENT", "LLM"), ("OUTPUT AGENT", "PERPLEXITY"),
    ("PSI", "OUTPUT GATE"), ("MMD", "OUTPUT GATE"), ("PERPLEXITY", "OUTPUT GATE"),
    ("EMBEDDINGS", "OUTPUT GATE"), ("FAISS", "OUTPUT GATE"),
    ("OUTPUT GATE", "DATABASE"),
]

_STATE_COLORS = {
    "IDLE": "#4A4A6A",
    "PROCESSING": "#FDCB6E",
    "SUCCESS": "#00B894",
    "WARNING": "#FDCB6E",
    "ERROR": "#FF6B6B",
}
_STATE_SIZES = {"IDLE": 10, "PROCESSING": 16, "SUCCESS": 13, "WARNING": 15, "ERROR": 17}

DEFAULT_NODE_STATES: dict[str, str] = {name: "IDLE" for name in NODE_POSITIONS}


def build_pipeline_figure(node_states: dict[str, str] | None = None, title: str = "NeuroLens AI — System Pipeline") -> go.Figure:
    """Builds the interactive 2D pipeline diagram. `node_states` may be a
    partial dict; any node not mentioned defaults to IDLE."""
    states = {**DEFAULT_NODE_STATES, **(node_states or {})}
    names = list(NODE_POSITIONS.keys())

    fig = go.Figure()

    # Edges first (drawn underneath the nodes), each as its own trace so
    # PROCESSING edges can be highlighted brighter than idle ones.
    for a, b in EDGES:
        xa, ya = NODE_POSITIONS[a]
        xb, yb = NODE_POSITIONS[b]
        active = states.get(a) == "PROCESSING" or states.get(b) == "PROCESSING"
        fig.add_trace(go.Scatter(
            x=[xa, xb], y=[ya, yb], mode="lines",
            line=dict(color="#FDCB6E" if active else "rgba(255,255,255,0.18)", width=5 if active else 2),
            hoverinfo="skip", showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[NODE_POSITIONS[n][0] for n in names],
        y=[NODE_POSITIONS[n][1] for n in names],
        mode="markers+text",
        text=names, textposition="top center", textfont=dict(size=10, color="#E6E6F0"),
        hovertext=[f"{n}: {states[n]}" for n in names], hoverinfo="text",
        marker=dict(
            size=[_STATE_SIZES[states[n]] for n in names],
            color=[_STATE_COLORS[states[n]] for n in names],
            line=dict(width=1, color="rgba(255,255,255,0.5)"),
        ),
        showlegend=False,
    ))

    fig.update_layout(
        title=title, height=620,
        paper_bgcolor="#0F1220", plot_bgcolor="#0F1220", font=dict(color="#E6E6F0"),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig
